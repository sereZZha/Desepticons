import argparse
import json
import math
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def seconds(stamp):
    return stamp.sec + stamp.nanosec / 1e9


class CourseProbe:
    def __init__(self, node):
        self.node = node
        self.truth = None
        self.ids = set()
        self.status = ActionClient(node, NavigateToPose, "/navigate_to_pose")
        self.initial = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        node.create_subscription(Odometry, "/odom/ground_truth", self.on_truth, qos_profile_sensor_data)
        node.create_subscription(String, "/aruco/detections", self.on_detection, 10)

    def on_truth(self, message):
        p = message.pose.pose
        self.truth = seconds(message.header.stamp), p.position.x, p.position.y, yaw(p.orientation)

    def on_detection(self, message):
        ids = json.loads(message.data)["ids"]
        if not isinstance(ids, list) or not all(type(marker) is int and 0 <= marker < 50 for marker in ids):
            raise ValueError(f"Некорректный формат ArUco: {message.data}")
        self.ids.update(ids)

    def run(self, args):
        deadline = time.monotonic() + args.wall_timeout
        while self.truth is None or not self.status.server_is_ready() or self.initial.get_subscription_count() == 0:
            if time.monotonic() > deadline:
                raise TimeoutError("Не готовы публичные интерфейсы")
            rclpy.spin_once(self.node, timeout_sec=.1)

        initial = PoseWithCovarianceStamped()
        initial.header.frame_id = "map"
        initial.pose.pose.orientation.w = 1.
        self.initial.publish(initial)
        begin = self.truth
        while self.truth[0] - begin[0] < 1:
            if time.monotonic() > deadline:
                raise TimeoutError("Симуляционное время остановилось")
            rclpy.spin_once(self.node, timeout_sec=.1)
        origin = self.truth
        target = NavigateToPose.Goal()
        target.pose.header.frame_id = "map"
        target.pose.pose.position.x = args.x
        target.pose.pose.position.y = args.y
        target.pose.pose.orientation.z = math.sin(args.yaw / 2)
        target.pose.pose.orientation.w = math.cos(args.yaw / 2)
        pending = self.status.send_goal_async(target)
        handle = None
        finished = None
        progress_at = origin[0]
        try:
            while time.monotonic() < deadline:
                rclpy.spin_once(self.node, timeout_sec=.1)
                if handle is None and pending.done():
                    handle = pending.result()
                    if not handle.accepted:
                        raise RuntimeError("Цель отклонена")
                    finished = handle.get_result_async()
                if finished is not None and finished.done():
                    break
                if self.truth[0] - progress_at >= 8:
                    print(json.dumps({"time_s": round(self.truth[0]-origin[0], 2),
                                      "world_xy": self.truth[1:3], "ids": sorted(self.ids)}), flush=True)
                    progress_at = self.truth[0]
            status = finished.result().status if finished is not None and finished.done() else None
            t, x, y, orientation = self.truth
            dx, dy = x-origin[1], y-origin[2]
            c, s = math.cos(origin[3]), math.sin(origin[3])
            error = math.hypot(c*dx+s*dy-args.x, -s*dx+c*dy-args.y)
            yaw_error = abs(math.degrees(math.remainder(orientation-origin[3]-args.yaw, 2*math.pi)))
            result = dict(status=status, position_error_m=error, yaw_error_deg=yaw_error,
                          sim_seconds=t-origin[0], ids=sorted(self.ids), truth=self.truth)
            print(json.dumps(result), flush=True)
            return status == GoalStatus.STATUS_SUCCEEDED and error <= .5 and yaw_error <= 30
        finally:
            if handle is not None and (finished is None or not finished.done()):
                cancel = handle.cancel_goal_async()
                rclpy.spin_until_future_complete(self.node, cancel, timeout_sec=3.)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", type=float, required=True)
    parser.add_argument("--y", type=float, default=0.)
    parser.add_argument("--yaw", type=float, default=0.)
    parser.add_argument("--wall-timeout", type=float, default=700.)
    args = parser.parse_args()
    rclpy.init(args=[])
    node = rclpy.create_node("t5_public_probe")
    try:
        return 0 if CourseProbe(node).run(args) else 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
