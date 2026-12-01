import math

import numpy as np


STAND_Q = np.array([0.0, 0.8536, -1.7072] * 4)
HIP_X = np.array([0.1881, 0.1881, -0.1881, -0.1881])
SIDE = np.array([-1.0, 1.0, -1.0, 1.0])
FOOT_Y = SIDE * 0.12675
DIAGONAL_PHASE = np.array([0.0, 0.5, 0.5, 0.0])
LINK = 0.213
HIP_OFFSET = SIDE * 0.08
MIN_Z = -0.38
MAX_Z = -0.19
STARTUP_RAMP = 0.65

PARAMETERS = (
    "frequency", "duty", "height", "lift", "stride_scale", "fore_offset",
    "roll_gain", "pitch_gain", "yaw_gain", "yaw_damping", "kp", "kd",
)
BASELINE = np.array([2.0, .62, .31, .095, 1.3, .0, .65, .65, 1.6, .25, 55., 1.2])
LOWER = np.array([1.25, .53, .27, .04, .75, -.045, 0., 0., .2, .03, 30., .3])
UPPER = np.array([3.10, .78, .35, .145, 2.3, .045, 1.8, 1.8, 4., .65, 90., 3.])


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def foot_angles(x, y, z):
    leg_z = -np.sqrt(np.maximum(y * y + z * z - HIP_OFFSET * HIP_OFFSET, .01))
    hip = np.arctan2(y, -z) - np.arctan2(HIP_OFFSET, -leg_z)
    cos_knee = (x * x + leg_z * leg_z) / (2 * LINK * LINK) - 1
    knee = -np.arccos(np.clip(cos_knee, -.98, .93))
    thigh = np.arctan2(-x, -leg_z) - knee / 2
    return np.column_stack((hip, thigh, knee)).ravel()


class WalkingPolicy:
    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float)
        if self.weights.shape != BASELINE.shape or not np.all(np.isfinite(self.weights)):
            raise ValueError("Некорректные веса политики Т3")
        if np.any(self.weights < LOWER) or np.any(self.weights > UPPER):
            raise ValueError("Веса политики Т3 вне рабочего диапазона")

    @property
    def gains(self):
        return float(self.weights[-2]), float(self.weights[-1])

    def targets(self, speed, elapsed, rpy, gyro, heading):
        freq, duty, height, lift, stride, offset, kr, kp, ky, kd, _, _ = self.weights
        roll, pitch, yaw = rpy
        turn = np.clip(-ky * math.remainder(yaw - heading, 2 * math.pi) - kd * gyro[2], -.75, .75)
        phase = (elapsed * freq + DIAGONAL_PHASE) % 1.0
        swing = np.clip((phase - duty) / (1.0 - duty), 0.0, 1.0)
        sweep = np.where(phase < duty, .5 - phase / duty, smoothstep(swing) - .5)
        cycle = stride * duty / freq
        x = offset + cycle * sweep * (speed - turn * FOOT_Y)
        y = HIP_OFFSET + cycle * sweep * turn * HIP_X
        swing_lift = lift * np.sin(math.pi * swing) ** 2
        z = -height + swing_lift + kr * roll * FOOT_Y - kp * pitch * HIP_X
        gait = foot_angles(x, y, np.clip(z, MIN_Z, MAX_Z))
        blend = smoothstep(elapsed / STARTUP_RAMP)
        return STAND_Q + blend * (gait - STAND_Q)
