from array import array
import argparse
import math
from pathlib import Path

from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, LaserScan
from tf2_ros import StaticTransformBroadcaster


class Course(Node):
    def __init__(self, path, scale):
        super().__init__("course_test_world")
        with Path(path).open("rb") as source:
            if source.readline().strip() != b"P5":
                raise ValueError("Ожидался файл PGM P5")
            width, height = (int(value) for value in source.readline().split())
            if source.readline().strip() != b"255":
                raise ValueError("Ожидалась глубина 8 бит")
            self.walls = (np.frombuffer(source.read(), dtype=np.uint8).reshape((height, width)) < 50)[::-1]
        import yaml
        self.config = yaml.safe_load(Path(path).with_suffix(".yaml").read_text())
        self.origin = np.array(self.config["origin"][:2])
        self.resolution = self.config["resolution"]
        self.sim_clock = self.create_publisher(Clock, "/clock", 10)
        self.imu = self.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
        self.lidar = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        self.truth = self.create_publisher(Odometry, "/odom/ground_truth", 10)
        self.create_subscription(Twist, "/cmd_vel", self.receive, 10)
        self.scale = scale
        self.t = 0.
        self.x, self.y, self.yaw = 0., 0., 0.
        self.command = Twist()
        self.command_time = 0.
        self.scan_time = 0.
        self.angles = np.linspace(-math.pi, math.pi, 721)
        self.distances = np.arange(.18, 8.19, .035)
        self.broadcaster = StaticTransformBroadcaster(self)
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = "trunk", "base_scan"
        tf.transform.rotation.w = 1.
        tf.transform.translation.x = .22
        tf.transform.translation.z = .1
        self.broadcaster.sendTransform(tf)
        self.create_timer(.02, self.advance)

    def receive(self, message):
        self.command, self.command_time = message, self.t

    def scan(self, stamp):
        sx = self.x + .22 * math.cos(self.yaw)
        sy = self.y + .22 * math.sin(self.yaw)
        points = self.angles + self.yaw
        x = sx + np.cos(points)[:, None] * self.distances
        y = sy + np.sin(points)[:, None] * self.distances
        cols = np.floor((x-self.origin[0])/self.resolution).astype(int)
        rows = np.floor((y-self.origin[1])/self.resolution).astype(int)
        height, width = self.walls.shape
        valid = (cols >= 0) & (rows >= 0) & (cols < width) & (rows < height)
        hits = valid & self.walls[np.clip(rows, 0, height-1), np.clip(cols, 0, width-1)]
        distances = np.where(np.any(hits, axis=1), self.distances[np.argmax(hits, axis=1)], np.inf)
        msg = LaserScan()
        msg.header.stamp, msg.header.frame_id = stamp, "base_scan"
        msg.angle_min, msg.angle_max = self.angles[0], self.angles[-1]
        msg.angle_increment = self.angles[1] - self.angles[0]
        msg.range_min, msg.range_max = .1, float(self.distances[-1])
        msg.ranges = array("f", distances)
        self.lidar.publish(msg)

    def advance(self):
        step = .02 * self.scale
        self.t += step
        cmd = self.command if self.t-self.command_time < .6 else Twist()
        self.x += step * (cmd.linear.x * math.cos(self.yaw) - cmd.linear.y * math.sin(self.yaw))
        self.y += step * (cmd.linear.x * math.sin(self.yaw) + cmd.linear.y * math.cos(self.yaw))
        self.yaw = math.remainder(self.yaw + step * cmd.angular.z, 2 * math.pi)

        timer = Clock()
        timer.clock.sec = int(self.t)
        timer.clock.nanosec = int((self.t-int(self.t)) * 1e9)
        self.sim_clock.publish(timer)
        sin, cos = math.sin(self.yaw/2), math.cos(self.yaw/2)
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = timer.clock, "trunk"
        imu.orientation.z, imu.orientation.w = sin, cos
        imu.angular_velocity.z = cmd.angular.z
        imu.linear_acceleration.z = 9.81
        self.imu.publish(imu)
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id = timer.clock, "world"
        odom.pose.pose.position.x, odom.pose.pose.position.y = self.x, self.y
        odom.pose.pose.position.z = .3
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = sin, cos
        self.truth.publish(odom)
        if self.t-self.scan_time >= .1 - 1e-8:
            self.scan_time = self.t
            self.scan(timer.clock)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("map")
    parser.add_argument("--scale", type=float, default=2.)
    args = parser.parse_args()
    rclpy.init(args=[])
    node = Course(args.map, args.scale)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
