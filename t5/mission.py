import math
import threading
import time

from action_msgs.msg import GoalStatus
import cv2
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener


from geometry import angle, set_yaw, xy


def frontier(grid, origin, resolution, position, goal, exclusions):
    known = (grid >= 0) & (grid <= 25)
    distance = cv2.distanceTransform((grid < 60).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    clearance = distance * resolution
    safe = known & (clearance >= .27)
    _, labels = cv2.connectedComponents(safe.astype(np.uint8), connectivity=4)
    indices = np.argwhere(safe)
    if not len(indices):
        return None, False
    points = origin + (indices[:, ::-1] + .5) * resolution
    nearest = np.argmin(np.sum((points-position) ** 2, axis=1))
    if np.linalg.norm(points[nearest] - position) > .45:
        return None, False
    label = labels[tuple(indices[nearest])]
    reachable = labels == label
    ix, iy = np.floor((goal-origin) / resolution).astype(int)
    height, width = grid.shape
    if 0 <= ix < width and 0 <= iy < height and reachable[iy, ix]:
        return goal, True

    pad = max(1, round(.18 / resolution))
    unknown = cv2.copyMakeBorder((grid < 0).astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=1)
    near_unknown = cv2.dilate(unknown, np.ones((2*pad+1, 2*pad+1), dtype=np.uint8))[pad:-pad, pad:-pad]
    rows, cols = np.where(reachable & (near_unknown != 0))
    points = origin + (np.column_stack((cols, rows)) + .5) * resolution
    travel = np.linalg.norm(points-position, axis=1)
    valid = travel > .37
    for point in exclusions:
        valid &= np.linalg.norm(points-point, axis=1) > .43
    if not valid.any():
        return None, False
    cost = np.linalg.norm(points-goal, axis=1) + .27 * travel
    cost -= .9 * np.minimum(clearance[rows, cols], .6)
    cost[~valid] = math.inf
    return points[np.argmin(cost)], False


class Mission(Node):
    def __init__(self):
        super().__init__("t5_mission")
        cv2.setNumThreads(1)
        self.group = ReentrantCallbackGroup()
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.grid = None
        self.await_map_after = -1
        self.mission_goal = None
        self.active = threading.Lock()
        self.nav = ActionClient(self, NavigateToPose, "/t5_nav/navigate_to_pose", callback_group=self.group)
        self.server = ActionServer(
            self, NavigateToPose, "/navigate_to_pose", execute_callback=self.execute,
            goal_callback=self.accept, cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=self.group,
        )
        self.create_subscription(OccupancyGrid, "/map", self.on_map,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.on_initial, 10)

    def accept(self, request):
        pose = request.pose
        q = pose.pose.orientation
        if pose.header.frame_id not in ("", "map"):
            return GoalResponse.REJECT
        if not all(math.isfinite(a) for a in (*xy(pose.pose.position), q.x, q.y, q.z, q.w)):
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT if self.active.acquire(blocking=False) else GoalResponse.REJECT

    def on_initial(self, _):
        self.await_map_after = self.get_clock().now().nanoseconds
        self.grid = None

    def on_map(self, msg):
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if stamp <= self.await_map_after:
            return
        self.grid = (np.array(msg.data, dtype=np.int8).reshape((msg.info.height, msg.info.width)),
                     xy(msg.info.origin.position), msg.info.resolution)

    def locate(self):
        try:
            t = self.buffer.lookup_transform("map", "trunk", Time()).transform
        except TransformException:
            return None
        return xy(t.translation), angle(t.rotation)

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def send(self, point, yaw):
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = map(float, point)
        set_yaw(pose.pose.orientation, yaw)
        return self.nav.send_goal_async(NavigateToPose.Goal(pose=pose), feedback_callback=self.feedback)

    def feedback(self, message):
        handle = self.mission_goal
        if handle is None or not handle.is_active:
            return
        original = message.feedback
        pose = original.current_pose
        if pose.header.frame_id == "map":
            original.distance_remaining = float(np.linalg.norm(xy(handle.request.pose.pose.position) - xy(pose.pose.position)))
        handle.publish_feedback(original)

    def sent_goal(self, pending):
        deadline = time.monotonic() + 8
        while rclpy.ok() and not pending.done() and time.monotonic() < deadline:
            time.sleep(.04)
        if pending.done():
            return pending.result()
        pending.add_done_callback(lambda future: self.cancel_late(future))
        return None

    def cancel_late(self, future):
        if (inner := future.result()) and inner.accepted:
            inner.cancel_goal_async()

    def follow(self, outer, point, yaw, final):
        inner = self.sent_goal(self.send(point, yaw))
        if inner is None or not inner.accepted:
            return False
        result = inner.get_result_async()
        deadline = self.now() + (420 if final else 150)
        while rclpy.ok() and not result.done():
            if outer.is_cancel_requested or self.now() >= deadline:
                inner.cancel_goal_async()
                stop_by = time.monotonic() + 5
                while rclpy.ok() and not result.done() and time.monotonic() < stop_by:
                    time.sleep(.04)
                return False
            time.sleep(.06)
        return result.done() and result.result().status == GoalStatus.STATUS_SUCCEEDED

    def execute(self, handle):
        self.mission_goal = handle
        try:
            return self.navigate(handle)
        except Exception as error:
            self.get_logger().error(str(error))
            handle.abort()
            return NavigateToPose.Result()
        finally:
            self.mission_goal = None
            self.active.release()

    def navigate(self, handle):
        start = self.now()
        failures = []
        last_choice = self.now()
        final_failures = 0
        best_final_distance = math.inf
        while rclpy.ok() and self.now() - start < 900:
            if handle.is_cancel_requested:
                handle.canceled()
                return NavigateToPose.Result()
            pose = self.locate()
            grid = self.grid
            if pose is None or grid is None or not self.nav.server_is_ready():
                time.sleep(.15)
                continue
            position, yaw = pose
            destination = xy(handle.request.pose.pose.position)
            goal_yaw = angle(handle.request.pose.pose.orientation)
            exclusions = [p for p, expiry in failures if expiry > self.now()]
            point, final = frontier(*grid, position, destination, exclusions)
            if point is None:
                if self.now() - last_choice > 40:
                    break
                time.sleep(.4)
                continue
            last_choice = self.now()
            if final:
                remaining = np.linalg.norm(point-position)
                if remaining < best_final_distance - .35:
                    best_final_distance = remaining
                    final_failures = 0
                heading = goal_yaw
            else:
                heading = math.atan2(point[1] - position[1], point[0] - position[0])
            self.get_logger().info(f'{"Цель" if final else "Разведка"}: {point[0]:.2f}, {point[1]:.2f}')
            if self.follow(handle, point, heading, final) and final:
                handle.succeed()
                return NavigateToPose.Result()
            if final:
                final_failures += 1
                if final_failures >= 4:
                    break
            else:
                failures = [(p, expiry) for p, expiry in failures if expiry > self.now()]
                failures.append((point, self.now() + 24))
            time.sleep(.20)
        if handle.is_cancel_requested:
            handle.canceled()
        else:
            handle.abort()
        return NavigateToPose.Result()


def main():
    rclpy.init()
    node = Mission()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
        executor.shutdown()
        node.destroy_node()


if __name__ == "__main__":
    main()
