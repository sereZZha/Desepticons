import math

import numpy as np


def angle(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def set_yaw(q, yaw):
    q.z, q.w = math.sin(yaw / 2), math.cos(yaw / 2)


def xy(obj):
    return np.array([obj.x, obj.y])


def rotate(value, yaw):
    x, y = value
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * x - s * y, s * x + c * y])
