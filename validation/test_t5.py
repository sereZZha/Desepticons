from array import array
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from aruco_node import make_detector, pixels
from mapping import Grid
from mission import frontier


class ArucoTests(unittest.TestCase):
    def test_detects_ids_with_rgb_row_padding(self):
        image = np.full((220, 280), 255, dtype=np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        image[45:145, 30:130] = cv2.aruco.generateImageMarker(dictionary, 7, 100)
        image[60:160, 155:255] = cv2.rotate(
            cv2.aruco.generateImageMarker(dictionary, 43, 100), cv2.ROTATE_90_CLOCKWISE)
        data = np.zeros((220, 848), dtype=np.uint8)
        data[:, :840] = np.repeat(image[:, :, None], 3, axis=2).reshape((220, 840))
        frame = SimpleNamespace(encoding="rgb8", height=220, width=280, step=848,
                                data=array("B", data.tobytes()))
        _, ids, _ = make_detector().detectMarkers(pixels(frame))
        self.assertEqual(set(ids.ravel()), {7, 43})

    def test_blank_frame_has_no_detection(self):
        _, ids, _ = make_detector().detectMarkers(np.full((220, 280), 255, np.uint8))
        self.assertIsNone(ids)


class MappingTests(unittest.TestCase):
    def test_free_ray_wall_and_expanding_origin(self):
        grid = Grid()
        for _ in range(2):
            grid.observe(np.zeros(2), np.zeros(2), np.array([[1., 0.], [0., 1.]]),
                         np.array([True, False]))
        grid.accommodate(np.array([[-8., -3.], [8., 7.]]))
        marked = grid.occupancy()
        checks = [([.5, 0.], 0), ([1., 0.], 100), ([0., .9], 0), ([3., 3.], -1)]
        for point, expected in checks:
            x, y = grid.coordinates(point)
            self.assertEqual(marked[y, x], expected)

    def test_frontier_stays_inside_connected_free_space(self):
        grid = np.full((40, 100), -1, dtype=np.int8)
        grid[12:28, :35] = 0
        grid[11, :35] = grid[28, :35] = 100
        grid[12:28, 54:90] = 0
        point, final = frontier(grid, np.zeros(2), .05, np.array([.3, 1.]), np.array([4., 1.]), [])
        self.assertFalse(final)
        self.assertGreater(point[0], 1.3)
        self.assertLess(point[0], 1.75)

    def test_reachable_goal_is_forwarded_unchanged(self):
        grid = np.full((40, 60), 100, dtype=np.int8)
        grid[8:32, 5:55] = 0
        goal = np.array([2.15, 1.])
        point, final = frontier(grid, np.zeros(2), .05, np.array([.6, 1.]), goal, [])
        self.assertTrue(final)
        np.testing.assert_array_equal(point, goal)


if __name__ == "__main__":
    unittest.main()
