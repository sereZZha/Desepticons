from array import array
import math

import cv2
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener

from geometry import angle, rotate, set_yaw, xy


RESOLUTION = .05
SCAN_LIMIT = 8.0
EXPANSION = 64


class Grid:
    def __init__(self):
        self.origin = np.array([-4., -4.])
        self.evidence = np.zeros((160, 160), dtype=np.int16)

    def coordinates(self, points):
        return np.floor((points - self.origin) / RESOLUTION).astype(np.int32)

    def accommodate(self, points):
        cells = self.coordinates(points)
        width, height = self.evidence.shape[::-1]
        lower = np.maximum(0, -cells.min(axis=0) + 2)
        upper = np.maximum(0, cells.max(axis=0) + 3 - [width, height])
        before = ((lower + EXPANSION - 1) // EXPANSION) * EXPANSION
        after = ((upper + EXPANSION - 1) // EXPANSION) * EXPANSION
        if before.any() or after.any():
            self.evidence = np.pad(self.evidence, ((before[1], after[1]), (before[0], after[0])))
            self.origin -= before * RESOLUTION

    def observe(self, scanner, robot, endpoints, hits):
        if not len(endpoints):
            return
        self.accommodate(np.vstack((scanner, robot, endpoints)))
        start = tuple(self.coordinates(scanner))
        end = self.coordinates(endpoints)
        free = np.zeros(self.evidence.shape, dtype=np.uint8)
        for column, row in end:
            cv2.line(free, start, (int(column), int(row)), 1, 1)
        cv2.circle(free, tuple(self.coordinates(robot)), round(.18 / RESOLUTION), 1, -1)
        wall = np.zeros_like(free)
        columns, rows = end[hits].T
        wall[rows, columns] = 1
        self.evidence[free.astype(bool) & (wall == 0)] -= 2
        self.evidence[wall.astype(bool)] += 5
        np.clip(self.evidence, -14, 14, out=self.evidence)

    def occupancy(self):
        return np.where(self.evidence >= 7, 100, np.where(self.evidence < 0, 0, -1)).astype(np.int8)


class Mapper(Node):
    def __init__(self):
        super().__init__("t5_mapping")
        cv2.setNumThreads(1)
        self.grid = Grid()
        self.offset = np.zeros(2), 0.
        self.pending_pose = None
        self.mapped = False
        self.last_scan = None
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = StaticTransformBroadcaster(self)
        self.publish_anchor()
        self.output = self.create_publisher(OccupancyGrid, "/map",
                                           QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(LaserScan, "/scan", self.scan, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.set_initial, 10)
        self.create_timer(.65, self.publish_map)

    def publish_anchor(self):
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = "map", "odom"
        offset, turn = self.offset
        tf.transform.translation.x, tf.transform.translation.y = map(float, offset)
        set_yaw(tf.transform.rotation, turn)
        self.broadcaster.sendTransform(tf)

    def set_initial(self, msg):
        pose = msg.pose.pose
        if msg.header.frame_id in ("", "map") and all(math.isfinite(v) for v in (*xy(pose.position),
                pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)):
            self.pending_pose = xy(pose.position), angle(pose.orientation)
            self.mapped = False

    def scan(self, msg):
        now = self.get_clock().now().nanoseconds
        if self.last_scan is not None and 0 <= now - self.last_scan < 140_000_000:
            return
        try:
            robot_tf = self.buffer.lookup_transform("odom", "trunk", Time()).transform
            scanner_tf = self.buffer.lookup_transform("odom", msg.header.frame_id, Time()).transform
        except TransformException:
            return
        robot = xy(robot_tf.translation)
        if self.pending_pose is not None:
            pos, yaw = self.pending_pose
            turn = yaw - angle(robot_tf.rotation)
            self.offset = pos - rotate(robot, turn), turn
            self.grid = Grid()
            self.pending_pose = None
            self.publish_anchor()
        offset, turn = self.offset
        robot = rotate(robot, turn) + offset
        scanner = rotate(xy(scanner_tf.translation), turn) + offset
        ranges = np.asarray(msg.ranges)
        limit = min(SCAN_LIMIT, msg.range_max)
        valid = (~np.isnan(ranges)) & (ranges >= max(msg.range_min, .18))
        angles = msg.angle_min + np.flatnonzero(valid) * msg.angle_increment
        c, s = np.cos(angles), np.sin(angles)
        q = scanner_tf.rotation
        x, y, z, w = q.x, q.y, q.z, q.w
        unit_x = (1-2*(y*y+z*z))*c + 2*(x*y-w*z)*s
        unit_y = 2*(x*y+w*z)*c + (1-2*(x*x+z*z))*s
        unit_z = 2*(x*z-w*y)*c + 2*(y*z+w*x)*s
        cp, sp = math.cos(turn), math.sin(turn)
        rays = np.column_stack((cp*unit_x-sp*unit_y, sp*unit_x+cp*unit_y))
        floor_limit = (.28 + scanner_tf.translation.z - .08) / np.maximum(-unit_z, 1e-4)
        limit = np.minimum(limit, floor_limit)
        lengths = np.minimum(ranges[valid], limit)
        hits = ranges[valid] < limit - .03
        endpoints = scanner + lengths[:, None] * rays
        self.grid.observe(scanner, robot, endpoints, hits)
        self.last_scan = now
        self.mapped = True

    def publish_map(self):
        if not self.mapped:
            return
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.info.resolution = RESOLUTION
        grid = self.grid.occupancy()
        msg.info.height, msg.info.width = grid.shape
        msg.info.origin.position.x, msg.info.origin.position.y = map(float, self.grid.origin)
        msg.info.origin.orientation.w = 1.
        msg.data = array("b", grid.tobytes())
        self.output.publish(msg)


def main():
    rclpy.init()
    node = Mapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
