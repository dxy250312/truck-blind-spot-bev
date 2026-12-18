#!/usr/bin/env python3
"""不连接真实摄像头的基础配置与映射测试。"""

import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from three_camera_bev import BevMapper, load_config


ROOT = Path(__file__).resolve().parents[1]


class DemoConfigTest(unittest.TestCase):
    def test_demo_config_has_three_cameras(self) -> None:
        config = load_config(ROOT / "config" / "demo_three_135.json")
        self.assertEqual(len(config["cameras"]), 3)
        self.assertEqual({camera["name"] for camera in config["cameras"]},
                         {"front", "middle", "rear"})

    def test_each_demo_map_has_valid_area(self) -> None:
        config_path = ROOT / "config" / "demo_three_135.json"
        config = load_config(config_path)
        canvas_size = tuple(config["canvas_size"])
        for camera in config["cameras"]:
            mapper = BevMapper(camera, canvas_size, config_path.parent)
            self.assertEqual(mapper.valid_mask.shape, (canvas_size[1], canvas_size[0]))
            self.assertGreater(cv2.countNonZero(mapper.valid_mask), 10000)
            dummy = np.zeros((camera["input_size"][1], camera["input_size"][0], 3), dtype=np.uint8)
            self.assertEqual(mapper.map_frame(dummy).shape, (canvas_size[1], canvas_size[0], 3))

    def test_live_example_is_explicitly_placeholder(self) -> None:
        path = ROOT / "config" / "jetson_three_uvc_135.example.json"
        with path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        self.assertEqual(config["calibration_status"], "placeholder")
        self.assertTrue(all(str(camera["source"]).startswith("v4l2://")
                            for camera in config["cameras"]))

    def test_rough_config_records_measured_camera_positions(self) -> None:
        path = ROOT / "config" / "jetson_three_uvc_135_rough.json"
        with path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        self.assertEqual(config["calibration_status"], "rough")
        self.assertAlmostEqual(config["installation"]["camera_height_m"], 2.19)
        self.assertAlmostEqual(config["installation"]["middle_b_x_m"], 1.095)
        self.assertAlmostEqual(config["installation"]["front_a_x_m"], 2.0)
        self.assertEqual([camera["source"] for camera in config["cameras"]],
                         ["v4l2:///dev/video4", "v4l2:///dev/video2", "v4l2:///dev/video0"])
        self.assertEqual([marker["label"] for marker in config["camera_markers_px"]],
                         ["A", "B", "C"])
        marker_y = [marker["center_px"][1] for marker in config["camera_markers_px"]]
        self.assertLess(marker_y[0], marker_y[1])
        self.assertLess(marker_y[1], marker_y[2])
        truck_left = min(point[0] for point in config["truck_polygon_px"])
        self.assertTrue(all(marker["center_px"][0] == truck_left
                            for marker in config["camera_markers_px"]))


if __name__ == "__main__":
    unittest.main()
