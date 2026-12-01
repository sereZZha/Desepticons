import argparse
import json
import math
import time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from unitree_go.msg import LowCmd


def timestamp(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--early-command", action="store_true")
    parser.add_argument("--speed", type=float, default=.30)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("t3_local_test")
    clock = None
    samples = []
    poses = []
    bare_count = 0

    def on_clock(message):
        nonlocal clock
        clock = timestamp(message.clock)

    def on_bare(_):
        nonlocal bare_count
        bare_count += 1

    def on_output(message):
        if clock is None:
            return
        motors = message.motor_cmd[:12]
        q = np.array([motor.q for motor in motors])
        fields = [getattr(m, k) for m in motors for k in ("q", "dq", "tau", "kp", "kd")]
        if not np.all(np.isfinite(fields)):
            raise RuntimeError("Некорректное число на /lowcmd")
        if np.any(q < [-.863, -.686, -2.818] * 4) or np.any(q > [.863, 4.501, -.888] * 4):
            raise RuntimeError("За пределами углов Т2")
        samples.append((clock, q))

    def on_pose(message):
        p = message.pose.pose.position
        q = message.pose.pose.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1., min(1., 2 * (q.w * q.y - q.z * q.x))))
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        poses.append((timestamp(message.header.stamp), p.x, p.y, p.z, roll, pitch, yaw))

    node.create_subscription(Clock, "/clock", on_clock, qos_profile_sensor_data)
    node.create_subscription(LowCmd, "/lowcmd", on_output, 100)
    node.create_subscription(LowCmd, "/lowcmd_bare", on_bare, qos_profile_sensor_data)
    node.create_subscription(Odometry, "/odom/ground_truth", on_pose, qos_profile_sensor_data)
    velocity = node.create_publisher(Twist, "/cmd_vel", 10)
    wall_limit = time.monotonic() + 100
    try:
        while not poses or not samples or velocity.get_subscription_count() == 0:
            if time.monotonic() > wall_limit:
                raise TimeoutError("Не появились ROS-интерфейсы")
            rclpy.spin_once(node, timeout_sec=.1)

        begin = clock
        start = None
        index = 0
        fall_since = None
        progress = 0.
        last_sent = -math.inf
        end = begin
        while time.monotonic() < wall_limit and end - begin < 91.5:
            rclpy.spin_once(node, timeout_sec=.05)
            if clock - last_sent >= .05:
                command = Twist()
                command.linear.x = args.speed if args.early_command or clock - begin >= 1.5 else 0.
                velocity.publish(command)
                last_sent = clock
            if index >= len(poses):
                continue
            end, x, y, z, roll, pitch, yaw = poses[index]
            index += 1
            if end < begin:
                continue
            invalid_pose = z < .16 or max(abs(roll), abs(pitch)) > math.radians(50)
            fall_since = end if invalid_pose and fall_since is None else fall_since if invalid_pose else None
            if fall_since is not None and end - fall_since > .5:
                raise RuntimeError(f"Зафиксировано падение на {end - begin:.2f} с")
            if start is None and end - begin >= 1.5:
                start = end, x, y, poses[0][-1]
            if start is not None:
                progress = (x - start[1]) * math.cos(start[3]) + (y - start[2]) * math.sin(start[3])
                if progress >= 3:
                    break

        if progress < 3 or bare_count == 0:
            raise RuntimeError(f"Т3 не прошёл: {progress:.3f} м, /lowcmd_bare: {bare_count}")
        window = [t for t, _ in samples if start[0] <= t < start[0] + 5]
        rate = len(window) / 5
        gap = max(np.diff(window))
        step = max(math.degrees(np.max(np.abs(b - a))) for (_, a), (_, b) in zip(samples, samples[1:]))
        if rate < 50 or gap > .1 or step > 5:
            raise RuntimeError(f"Т2: {rate:.1f} Гц, пауза {gap:.3f} с, шаг {step:.3f}°")
        print(json.dumps(dict(forward_m=progress, seconds=end - start[0], rate_hz=rate,
                              max_gap_ms=gap * 1000, max_step_deg=step,
                              early_command=args.early_command, speed_mps=args.speed)), flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
