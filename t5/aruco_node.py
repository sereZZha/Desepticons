import json

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import String


CAMERAS = ("camera", "camera_chin", "camera_left", "camera_right", "camera_rearDown")
COLOR = {"rgb8": cv2.COLOR_RGB2GRAY, "bgr8": cv2.COLOR_BGR2GRAY,
         "rgba8": cv2.COLOR_RGBA2GRAY, "bgra8": cv2.COLOR_BGRA2GRAY}


def pixels(msg):
    encoding = msg.encoding
    if encoding == "mono8":
        return np.ndarray((msg.height, msg.width), dtype=np.uint8, buffer=msg.data, strides=(msg.step, 1))
    if encoding not in COLOR:
        return None
    channels = 4 if encoding in ("rgba8", "bgra8") else 3
    frame = np.ndarray((msg.height, msg.width, channels), dtype=np.uint8, buffer=msg.data,
                       strides=(msg.step, channels, 1))
    return cv2.cvtColor(frame, COLOR[encoding])


def make_detector():
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.015
    params.adaptiveThreshWinSizeMax = 33
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.ArucoDetector(dictionary, params)


class MarkerNode(Node):
    def __init__(self):
        super().__init__("t5_aruco")
        cv2.setNumThreads(1)
        self.detector = make_detector()
        self.output = self.create_publisher(String, "/aruco/detections", 10)
        for camera in CAMERAS:
            self.create_subscription(Image, f"/{camera}/image_raw", self.detect, QoSProfile(depth=1))

    def detect(self, msg):
        try:
            gray = pixels(msg)
            if gray is None:
                return
            _, ids, _ = self.detector.detectMarkers(gray)
        except (ValueError, cv2.error) as error:
            self.get_logger().warning(str(error), throttle_duration_sec=5.0)
            return
        if ids is not None:
            payload = json.dumps({"ids": sorted(set(ids.ravel().tolist()))}, separators=(",", ":"))
            self.output.publish(String(data=payload))


def main():
    rclpy.init()
    node = MarkerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
