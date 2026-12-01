import json
import math
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from unitree_go.msg import LowCmd, LowState

from safety_block import MODE_SERVO, SafetyBlockNode
from t3_policy import PARAMETERS, STAND_Q, WalkingPolicy


class WalkingNode(Node):
    def __init__(self):
        super().__init__("t3_walking")
        self.set_parameters([Parameter("use_sim_time", value=True)])
        record = json.loads(Path(__file__).with_name("t3_weights.json").read_text())
        if tuple(record["parameters"]) != PARAMETERS:
            raise ValueError("Неверный порядок параметров Т3")
        self.policy = WalkingPolicy(record["weights"])
        self.speed = 0.0
        self.state = None
        self.heading = None
        self.started_at = None
        self.output = self.create_publisher(LowCmd, "/lowcmd_bare", 10)
        self.create_subscription(Twist, "/cmd_vel", self.receive_velocity, qos_profile_sensor_data)
        self.create_subscription(LowState, "/lowstate", self.receive_state, qos_profile_sensor_data)
        self.create_timer(.02, self.send_targets)

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def receive_velocity(self, message):
        speed = float(message.linear.x)
        self.speed = min(.6, max(0., speed)) if math.isfinite(speed) else 0.

    def receive_state(self, message):
        rpy = np.asarray(message.imu_state.rpy, dtype=float)
        gyro = np.asarray(message.imu_state.gyroscope, dtype=float)
        if not np.all(np.isfinite(rpy)) or not np.all(np.isfinite(gyro)):
            self.state = None
            return
        if self.heading is None:
            self.heading = rpy[2]
        self.state = self.now(), rpy, gyro

    def send_targets(self):
        now = self.now()
        if self.state is None or not 0 <= now - self.state[0] <= .15:
            self.started_at = None
            return

        if self.speed == 0:
            self.started_at = None
            angles, kp, kd = STAND_Q, 40., 2.
        else:
            if self.started_at is None or now < self.started_at:
                self.started_at = now
            _, rpy, gyro = self.state
            angles = self.policy.targets(self.speed, now - self.started_at, rpy, gyro, self.heading)
            kp, kd = self.policy.gains

        message = LowCmd()
        for i, angle in enumerate(angles):
            motor = message.motor_cmd[i]
            motor.mode = MODE_SERVO
            motor.q = float(angle)
            motor.kp = kp
            motor.kd = kd
        self.output.publish(message)


def main():
    rclpy.init()
    executor = SingleThreadedExecutor()
    nodes = []
    try:
        nodes.append(SafetyBlockNode())
        nodes.append(WalkingNode())
        for node in nodes:
            executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
