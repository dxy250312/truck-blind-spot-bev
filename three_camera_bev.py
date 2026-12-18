#!/usr/bin/env python3
"""三路 135° 摄像头采集、时间对齐与单侧 2D BEV 融合原型。"""

from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from collections import deque
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class FramePacket:
    """采集线程交给同步器的不可变帧描述。"""

    frame: np.ndarray
    timestamp: float
    sequence: int


class CameraWorker:
    """每路摄像头独立采集，只保留有限队列，避免断流后无限积帧。"""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.name = str(config["name"])
        self.source = config["source"]
        self.width, self.height = map(int, config.get("input_size", [1280, 720]))
        self.fps = float(config.get("fps", 30.0))
        self.queue: Deque[FramePacket] = deque(maxlen=int(config.get("queue_size", 6)))
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"capture-{self.name}", daemon=True)
        self.online = False
        self.last_error = "尚未启动"
        self.received = 0
        self.queue_overwrites = 0

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    def snapshot(self) -> Tuple[List[FramePacket], Dict[str, Any]]:
        with self.lock:
            return list(self.queue), {
                "online": self.online,
                "error": self.last_error,
                "received": self.received,
                "queue_overwrites": self.queue_overwrites,
            }

    def _publish(self, frame: np.ndarray, timestamp: float) -> None:
        with self.lock:
            if len(self.queue) == self.queue.maxlen:
                self.queue_overwrites += 1
            self.received += 1
            self.queue.append(FramePacket(frame, timestamp, self.received))
            self.online = True
            self.last_error = ""

    def _set_error(self, message: str) -> None:
        with self.lock:
            self.online = False
            self.last_error = message

    def _open_capture(self) -> cv2.VideoCapture:
        source = self.source
        if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
            capture = cv2.VideoCapture(int(source), cv2.CAP_V4L2)
        elif isinstance(source, str) and source.startswith("gst://"):
            capture = cv2.VideoCapture(source[6:], cv2.CAP_GSTREAMER)
        elif isinstance(source, str) and source.startswith("v4l2://"):
            capture = cv2.VideoCapture(source[7:], cv2.CAP_V4L2)
        else:
            capture = cv2.VideoCapture(str(source))

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.fps)
        fourcc = str(self.config.get("fourcc", "MJPG"))
        if len(fourcc) == 4:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    def _run_synthetic(self) -> None:
        role = str(self.source).split("//", 1)[-1].lower()
        interval = 1.0 / max(self.fps, 1.0)
        frame_index = 0
        next_deadline = time.monotonic()
        while not self.stop_event.is_set():
            frame = render_synthetic_frame(role, frame_index, self.width, self.height)
            self._publish(frame, time.monotonic())
            frame_index += 1
            next_deadline += interval
            self.stop_event.wait(max(0.0, next_deadline - time.monotonic()))

    def _run(self) -> None:
        if isinstance(self.source, str) and self.source.startswith("synthetic://"):
            self._run_synthetic()
            return

        reconnect_seconds = float(self.config.get("reconnect_seconds", 1.0))
        loop_file = bool(self.config.get("loop_file", False))
        is_video_file = str(self.config.get("source_type", "")) == "video_file"
        realtime_file = bool(self.config.get("realtime_file", True))
        file_deadline = time.monotonic()
        capture: Optional[cv2.VideoCapture] = None
        while not self.stop_event.is_set():
            if capture is None or not capture.isOpened():
                capture = self._open_capture()
                if not capture.isOpened():
                    self._set_error("打开失败，等待重连")
                    capture.release()
                    capture = None
                    self.stop_event.wait(reconnect_seconds)
                    continue

            ok, frame = capture.read()
            if ok and frame is not None and frame.size:
                self._publish(frame, time.monotonic())
                if is_video_file and realtime_file:
                    actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
                    interval = 1.0 / max(actual_fps if actual_fps > 0 else self.fps, 1.0)
                    file_deadline += interval
                    self.stop_event.wait(max(0.0, file_deadline - time.monotonic()))
                continue

            if is_video_file and loop_file:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                file_deadline = time.monotonic()
                continue

            if is_video_file:
                self._set_error("视频文件播放结束")
                break

            self._set_error("读取失败，等待重连")
            capture.release()
            capture = None
            self.stop_event.wait(reconnect_seconds)

        if capture is not None:
            capture.release()


def render_synthetic_frame(role: str, index: int, width: int, height: int) -> np.ndarray:
    """生成三路具有共同地面纹理的假视频，只用于验证程序链路。"""

    image = np.full((height, width, 3), (60, 62, 64), dtype=np.uint8)
    offsets = {"rear": 0, "middle": 360, "front": 720}
    offset = offsets.get(role, 0)
    span = 560

    # 使用全局坐标生成纹理，相邻相机因此能看到可对齐的重叠内容。
    for global_x in range(0, 1401, 80):
        x = int((global_x - offset) / span * width)
        if 0 <= x < width:
            cv2.line(image, (x, 0), (x, height), (68, 70, 72), 1)
    for y in range(40, height, 70):
        cv2.line(image, (0, y), (width, y), (75, 77, 79), 1)
    cv2.line(image, (0, int(height * 0.72)), (width, int(height * 0.72)), (220, 220, 220), 5)

    moving_global_x = 80 + (index * 4) % 1260
    local_x = int((moving_global_x - offset) / span * width)
    if -30 < local_x < width + 30:
        cv2.circle(image, (local_x, int(height * 0.55)), 18, (40, 80, 220), -1)
        cv2.circle(image, (local_x, int(height * 0.55)), 24, (80, 120, 255), 2)

    cv2.putText(image, f"SYNTHETIC {role.upper()}", (18, 36), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(image, f"FRAME {index:06d}", (18, 68), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (190, 190, 190), 1, cv2.LINE_AA)
    return image


class BevMapper:
    """在启动时生成 BEV 到原图的反向查找表，运行时只执行一次 remap。"""

    def __init__(self, camera_config: Dict[str, Any], canvas_size: Tuple[int, int], base_dir: Path) -> None:
        self.config = camera_config
        self.name = str(camera_config["name"])
        self.input_size = tuple(map(int, camera_config.get("input_size", [1280, 720])))
        self.canvas_size = canvas_size
        self.base_dir = base_dir
        self.map_x, self.map_y, self.valid_mask = self._build_maps()
        feather = max(1.0, float(camera_config.get("feather_radius_px", 45)))
        distance = cv2.distanceTransform(self.valid_mask, cv2.DIST_L2, 3)
        self.weight = np.clip(distance / feather, 0.0, 1.0).astype(np.float32)
        self.weight[self.valid_mask == 0] = 0.0

    def _homography_from_config(self, key: str) -> np.ndarray:
        if key in self.config:
            return np.asarray(self.config[key], dtype=np.float64).reshape(3, 3)
        source_points = np.asarray(self.config["source_points"], dtype=np.float32)
        bev_points = np.asarray(self.config["bev_points"], dtype=np.float32)
        if len(source_points) == 4:
            return cv2.getPerspectiveTransform(source_points, bev_points).astype(np.float64)
        homography, _ = cv2.findHomography(source_points, bev_points, cv2.RANSAC)
        if homography is None:
            raise ValueError(f"{self.name}: 无法求得单应矩阵")
        return homography

    def _destination_to_source(self, source_to_bev: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        canvas_width, canvas_height = self.canvas_size
        grid_x, grid_y = np.meshgrid(np.arange(canvas_width, dtype=np.float32),
                                     np.arange(canvas_height, dtype=np.float32))
        points = np.stack((grid_x, grid_y), axis=-1).reshape(-1, 1, 2)
        mapped = cv2.perspectiveTransform(points, np.linalg.inv(source_to_bev)).reshape(
            canvas_height, canvas_width, 2)
        return mapped[:, :, 0].astype(np.float32), mapped[:, :, 1].astype(np.float32)

    def _build_maps(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mode = str(self.config.get("mapping", "homography"))
        input_width, input_height = self.input_size

        if mode == "direct_map":
            map_path = (self.base_dir / self.config["map_file"]).resolve()
            with np.load(map_path) as data:
                map_x = data["map_x"].astype(np.float32)
                map_y = data["map_y"].astype(np.float32)
                file_mask = data["mask"].astype(np.uint8) if "mask" in data else None
        elif mode == "fisheye_homography":
            camera_matrix = np.asarray(self.config["camera_matrix"], dtype=np.float64).reshape(3, 3)
            distortion = np.asarray(self.config["distortion"], dtype=np.float64).reshape(4, 1)
            new_matrix = np.asarray(self.config.get("new_camera_matrix", camera_matrix),
                                    dtype=np.float64).reshape(3, 3)
            undistort_x, undistort_y = cv2.fisheye.initUndistortRectifyMap(
                camera_matrix, distortion, np.eye(3), new_matrix,
                (input_width, input_height), cv2.CV_32FC1)
            homography = self._homography_from_config("homography_undistorted_to_bev")
            to_undistort_x, to_undistort_y = self._destination_to_source(homography)
            map_x = cv2.remap(undistort_x, to_undistort_x, to_undistort_y,
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
            map_y = cv2.remap(undistort_y, to_undistort_x, to_undistort_y,
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
            file_mask = None
        elif mode == "homography":
            # 该模式用于链路自检；135°真实镜头应使用 fisheye_homography 或 direct_map。
            homography = self._homography_from_config("homography_source_to_bev")
            map_x, map_y = self._destination_to_source(homography)
            file_mask = None
        else:
            raise ValueError(f"{self.name}: 不支持的映射模式 {mode}")

        canvas_width, canvas_height = self.canvas_size
        if map_x.shape != (canvas_height, canvas_width) or map_y.shape != map_x.shape:
            raise ValueError(f"{self.name}: 查找表尺寸必须等于 BEV 画布尺寸")
        valid = ((map_x >= 0) & (map_y >= 0) &
                 (map_x < input_width - 1) & (map_y < input_height - 1)).astype(np.uint8)
        if file_mask is not None:
            valid &= (file_mask > 0).astype(np.uint8)
        polygon = self.config.get("valid_polygon_bev")
        if polygon:
            polygon_mask = np.zeros_like(valid)
            cv2.fillPoly(polygon_mask, [np.asarray(polygon, dtype=np.int32)], 1)
            valid &= polygon_mask
        return map_x, map_y, valid

    def map_frame(self, frame: np.ndarray) -> np.ndarray:
        input_width, input_height = self.input_size
        if frame.shape[1] != input_width or frame.shape[0] != input_height:
            frame = cv2.resize(frame, (input_width, input_height), interpolation=cv2.INTER_AREA)
        return cv2.remap(frame, self.map_x, self.map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


class BevComposer:
    """执行曝光补偿、羽化融合与车辆/风险区叠加。"""

    def __init__(self, config: Dict[str, Any], mappers: Sequence[BevMapper]) -> None:
        self.config = config
        self.mappers = list(mappers)
        self.width, self.height = map(int, config["canvas_size"])
        self.gains = [np.ones(3, dtype=np.float32) for _ in self.mappers]
        self.gain_alpha = float(config.get("exposure_gain_alpha", 0.08))

    def _background(self) -> np.ndarray:
        image = np.full((self.height, self.width, 3), (32, 35, 38), dtype=np.uint8)
        if not bool(self.config.get("show_grid", True)):
            return image
        step = int(self.config.get("grid_step_px", 50))
        for x in range(0, self.width, step):
            cv2.line(image, (x, 0), (x, self.height), (44, 47, 50), 1)
        for y in range(0, self.height, step):
            cv2.line(image, (0, y), (self.width, y), (44, 47, 50), 1)
        return image

    def _update_exposure(self, images: Dict[int, np.ndarray]) -> None:
        if len(images) < 2 or not bool(self.config.get("exposure_compensation", True)):
            return
        reference_index = next((i for i in images if "middle" in self.mappers[i].name.lower()),
                               next(iter(images)))
        reference = images[reference_index]
        for index, image in images.items():
            if index == reference_index:
                continue
            overlap = ((self.mappers[index].valid_mask > 0) &
                       (self.mappers[reference_index].valid_mask > 0)).astype(np.uint8)
            if cv2.countNonZero(overlap) < 500:
                continue
            ref_mean = np.asarray(cv2.mean(reference, mask=overlap)[:3], dtype=np.float32)
            cur_mean = np.asarray(cv2.mean(image, mask=overlap)[:3], dtype=np.float32)
            target = np.clip(ref_mean / np.maximum(cur_mean, 1.0), 0.70, 1.30)
            self.gains[index] = ((1.0 - self.gain_alpha) * self.gains[index] +
                                 self.gain_alpha * target)

    def compose(self, selected: Dict[int, FramePacket], statuses: Sequence[Dict[str, Any]],
                skew_ms: Optional[float], measured_fps: float) -> np.ndarray:
        mapped = {index: self.mappers[index].map_frame(packet.frame)
                  for index, packet in selected.items()}
        self._update_exposure(mapped)
        accumulator = np.zeros((self.height, self.width, 3), dtype=np.float32)
        weight_sum = np.zeros((self.height, self.width), dtype=np.float32)
        for index, image in mapped.items():
            corrected = np.clip(image.astype(np.float32) * self.gains[index], 0, 255)
            weight = self.mappers[index].weight
            accumulator += corrected * weight[:, :, None]
            weight_sum += weight

        output = self._background()
        valid = weight_sum > 1e-4
        output[valid] = np.clip(accumulator[valid] / weight_sum[valid, None], 0, 255).astype(np.uint8)
        self._draw_vehicle_overlay(output)
        if bool(self.config.get("show_status", True)):
            self._draw_status(output, selected, statuses, skew_ms, measured_fps)
        return output

    def _draw_vehicle_overlay(self, image: np.ndarray) -> None:
        overlay = image.copy()
        colors = {"green": (55, 155, 70), "amber": (30, 175, 235), "red": (45, 55, 220)}
        if bool(self.config.get("show_danger_zones", True)):
            for zone in self.config.get("danger_zones", []):
                points = np.asarray(zone["points_px"], dtype=np.int32)
                color = colors.get(str(zone.get("level", "green")), (100, 100, 100))
                cv2.fillPoly(overlay, [points], color)
                cv2.polylines(image, [points], True, color, 2, cv2.LINE_AA)
            alpha = float(self.config.get("danger_zone_alpha", 0.16))
            cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0, image)

        truck = self.config.get("truck_polygon_px")
        if truck:
            points = np.asarray(truck, dtype=np.int32)
            cv2.fillPoly(image, [points], (68, 74, 82))
            cv2.polylines(image, [points], True, (205, 210, 215), 2, cv2.LINE_AA)
            truck_label = str(self.config.get("truck_label", "TRUCK"))
            if truck_label:
                center = tuple(np.mean(points, axis=0).astype(int))
                cv2.putText(image, truck_label, (center[0] - 35, center[1] + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2,
                            cv2.LINE_AA)

        # 在车辆左侧标明三只相机，防止现场把车头、车尾或监测侧看反。
        for marker in self.config.get("camera_markers_px", []):
            center = tuple(map(int, marker["center_px"]))
            label = str(marker["label"])
            protrude = max(8, int(marker.get("protrude_px", 28)))
            tip = (center[0] - protrude, center[1])
            cv2.line(image, center, tip, (80, 205, 245), 3, cv2.LINE_AA)
            cv2.circle(image, tip, 7, (80, 205, 245), -1, cv2.LINE_AA)
            cv2.putText(image, label, (tip[0] - 22, tip[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 2,
                        cv2.LINE_AA)

    def _draw_status(self, image: np.ndarray, selected: Dict[int, FramePacket],
                     statuses: Sequence[Dict[str, Any]], skew_ms: Optional[float],
                     measured_fps: float) -> None:
        cv2.rectangle(image, (0, 0), (self.width, 38), (14, 17, 20), -1)
        cv2.putText(image, "THREE-CAMERA 2D BEV", (14, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.68, (238, 238, 238), 2, cv2.LINE_AA)
        sync_limit = float(self.config.get("sync_tolerance_ms", 45.0))
        sync_ok = skew_ms is not None and skew_ms <= sync_limit
        sync_text = "SYNC --" if skew_ms is None else f"SYNC {skew_ms:.1f} ms"
        sync_color = (70, 210, 90) if sync_ok else (40, 170, 240)
        cv2.putText(image, sync_text, (self.width - 250, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, sync_color, 2, cv2.LINE_AA)
        cv2.putText(image, f"{measured_fps:.1f} FPS", (self.width - 105, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1, cv2.LINE_AA)

        for index, mapper in enumerate(self.mappers):
            x = 16 + index * 170
            active = index in selected
            color = (70, 210, 90) if active else ((40, 170, 240) if statuses[index]["online"] else (50, 60, 220))
            cv2.circle(image, (x, self.height - 18), 7, color, -1)
            cv2.putText(image, mapper.name.upper(), (x + 13, self.height - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 225, 225), 1, cv2.LINE_AA)

        calibration_status = str(self.config.get("calibration_status", "placeholder"))
        if calibration_status != "verified":
            if calibration_status == "demo":
                warning = "DEMO SOURCE - NOT CALIBRATED"
            elif calibration_status == "rough":
                warning = "ROUGH ALIGNMENT - NOT METRIC"
            else:
                warning = "CALIBRATION PLACEHOLDER"
            warning_width = cv2.getTextSize(warning, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
            cv2.putText(image, warning, ((self.width - warning_width) // 2, self.height - 43),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 180, 245), 1, cv2.LINE_AA)


class BevPreviewState:
    """保存最新 BEV JPEG，供浏览器线程读取。"""

    def __init__(self, jpeg_quality: int) -> None:
        self.jpeg_quality = int(np.clip(jpeg_quality, 40, 95))
        self.condition = threading.Condition()
        self.jpeg: Optional[bytes] = None
        self.sequence = 0
        self.status: Dict[str, Any] = {"ready": False}

    def publish(self, image: np.ndarray, status: Dict[str, Any]) -> None:
        ok, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        with self.condition:
            self.jpeg = encoded.tobytes()
            self.sequence += 1
            self.status = {"ready": True, **status}
            self.condition.notify_all()

    def snapshot(self) -> Tuple[Optional[bytes], int, Dict[str, Any]]:
        with self.condition:
            return self.jpeg, self.sequence, dict(self.status)


class BevPreviewServer(ThreadingHTTPServer):
    """为调试页面提供并发请求和及时断开的后台线程。"""

    daemon_threads = True
    request_queue_size = 32

    def __init__(self, address: Tuple[str, int], state: BevPreviewState) -> None:
        self.state = state
        super().__init__(address, BevPreviewHandler)


class BevPreviewHandler(BaseHTTPRequestHandler):
    """提供单张截图、MJPEG 和运行状态。"""

    server: BevPreviewServer

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def _send_bytes(self, body: bytes, content_type: str,
                    status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_bytes(self._html().encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/snapshot.jpg":
            jpeg, _, _ = self.server.state.snapshot()
            if jpeg is None:
                self._send_bytes("BEV 尚未生成".encode("utf-8"), "text/plain; charset=utf-8",
                                 HTTPStatus.SERVICE_UNAVAILABLE)
            else:
                self._send_bytes(jpeg, "image/jpeg")
        elif path == "/status.json":
            _, _, status = self.server.state.snapshot()
            self._send_bytes(json.dumps(status, ensure_ascii=False).encode("utf-8"),
                             "application/json; charset=utf-8")
        elif path == "/stream.mjpg":
            self._stream_mjpeg()
        else:
            self._send_bytes(b"Not Found", "text/plain", HTTPStatus.NOT_FOUND)

    def _stream_mjpeg(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last_sequence = -1
        try:
            while True:
                with self.server.state.condition:
                    self.server.state.condition.wait_for(
                        lambda: self.server.state.sequence != last_sequence, timeout=15.0)
                    jpeg = self.server.state.jpeg
                    sequence = self.server.state.sequence
                if jpeg is None or sequence == last_sequence:
                    continue
                last_sequence = sequence
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return

    @staticmethod
    def _html() -> str:
        return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>三路摄像头 2D 俯视拼接</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, sans-serif; }
    body { margin: 0; background: #111418; color: #edf1f5; }
    main { width: min(96vw, 980px); margin: 20px auto; }
    h1 { margin: 0 0 8px; font-size: 22px; }
    p { margin: 0 0 14px; color: #aab4be; }
    .stage { background: #050607; border: 1px solid #343a40; border-radius: 14px;
             overflow: hidden; box-shadow: 0 10px 32px #0008; }
    img { display: block; width: 100%; height: auto; object-fit: contain; }
    .note { margin-top: 10px; font-size: 13px; color: #e6ad52; }
  </style>
</head>
<body><main>
  <h1>卡车单侧三摄像头 2D 俯视拼接</h1>
  <p>车头 A 在上、B 在中、车尾 C 在下；摄像头与拼接地面位于车辆左侧。</p>
  <div class="stage"><img id="bev" src="/stream.mjpg" alt="实时 2D 俯视拼接"></div>
  <div class="note">当前为粗对齐版本，完成地面控制点和鱼眼内参标定前不可用于距离测量。</div>
</main></body></html>"""


def select_synchronized_packets(workers: Sequence[CameraWorker], stale_ms: float) -> Tuple[
        Dict[int, FramePacket], List[Dict[str, Any]], Optional[float]]:
    """以各在线队列最新时间的最小值为基准，选择最邻近的三路帧。"""

    now = time.monotonic()
    snapshots = [worker.snapshot() for worker in workers]
    statuses = [status for _, status in snapshots]
    active_queues: Dict[int, List[FramePacket]] = {}
    for index, (packets, _) in enumerate(snapshots):
        if packets and (now - packets[-1].timestamp) * 1000.0 <= stale_ms:
            active_queues[index] = packets
    if not active_queues:
        return {}, statuses, None

    target = min(packets[-1].timestamp for packets in active_queues.values())
    selected = {index: min(packets, key=lambda packet: abs(packet.timestamp - target))
                for index, packets in active_queues.items()}
    timestamps = [packet.timestamp for packet in selected.values()]
    skew_ms = (max(timestamps) - min(timestamps)) * 1000.0 if len(timestamps) > 1 else 0.0
    return selected, statuses, skew_ms


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if len(config.get("cameras", [])) != 3:
        raise ValueError("配置必须且只能包含前、中、后三路摄像头")
    if len(config.get("canvas_size", [])) != 2:
        raise ValueError("canvas_size 必须为 [宽, 高]")
    return config


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="三路 135° 摄像头单侧 2D BEV")
    parser.add_argument("--config", type=Path, required=True, help="JSON 配置文件")
    parser.add_argument("--headless", action="store_true", help="不创建显示窗口")
    parser.add_argument("--max-frames", type=int, default=0, help="处理帧数，0 表示持续运行")
    parser.add_argument("--snapshot", type=Path, help="退出前保存最后一帧")
    parser.add_argument("--output-video", type=Path, help="可选的 MP4 输出路径")
    parser.add_argument("--allow-placeholder", action="store_true", help="允许用未验收标定检查采集链路")
    parser.add_argument("--web-host", default="127.0.0.1", help="启用浏览器预览时的监听地址")
    parser.add_argument("--web-port", type=int, default=0, help="浏览器预览端口，0 表示关闭")
    parser.add_argument("--jpeg-quality", type=int, default=78, help="网页预览 JPEG 质量")
    return parser.parse_args()


def run() -> int:
    args = parse_arguments()
    config_path = args.config.resolve()
    config = load_config(config_path)
    # 视频测试配置允许使用相对于配置文件目录的路径，便于整套数据搬运。
    for camera in config["cameras"]:
        if camera.get("source_type") == "video_file":
            source_path = Path(str(camera["source"]))
            if not source_path.is_absolute():
                camera["source"] = str((config_path.parent / source_path).resolve())
    calibration_status = str(config.get("calibration_status", "placeholder"))
    if calibration_status == "placeholder" and not args.allow_placeholder:
        raise RuntimeError("当前是占位标定；仅检查采集时请加 --allow-placeholder，实车使用前必须完成标定")

    canvas_size = tuple(map(int, config["canvas_size"]))
    mappers = [BevMapper(camera, canvas_size, config_path.parent) for camera in config["cameras"]]
    workers = [CameraWorker(camera) for camera in config["cameras"]]
    composer = BevComposer(config, mappers)
    preview_state: Optional[BevPreviewState] = None
    preview_server: Optional[BevPreviewServer] = None
    preview_thread: Optional[threading.Thread] = None
    if args.web_port > 0:
        preview_state = BevPreviewState(args.jpeg_quality)
        preview_server = BevPreviewServer((args.web_host, args.web_port), preview_state)
        preview_thread = threading.Thread(target=preview_server.serve_forever,
                                          name="bev-web", daemon=True)
        preview_thread.start()
        print(f"BEV 实时页面：http://{args.web_host}:{args.web_port}", flush=True)
    for worker in workers:
        worker.start()

    stopping = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    writer: Optional[cv2.VideoWriter] = None
    if args.output_video:
        args.output_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(args.output_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                 float(config.get("output_fps", 30.0)), canvas_size)
        if not writer.isOpened():
            raise RuntimeError(f"无法创建输出视频：{args.output_video}")

    output_fps = float(config.get("output_fps", 30.0))
    frame_interval = 1.0 / max(output_fps, 1.0)
    next_deadline = time.monotonic()
    frame_count = 0
    measured_fps = 0.0
    last_fps_time = time.monotonic()
    fps_window_frames = 0
    last_output: Optional[np.ndarray] = None
    try:
        while not stopping:
            selected, statuses, skew_ms = select_synchronized_packets(
                workers, float(config.get("stale_frame_ms", 500.0)))
            last_output = composer.compose(selected, statuses, skew_ms, measured_fps)
            frame_count += 1
            fps_window_frames += 1
            elapsed = time.monotonic() - last_fps_time
            if elapsed >= 1.0:
                measured_fps = fps_window_frames / elapsed
                fps_window_frames = 0
                last_fps_time = time.monotonic()
            if writer is not None:
                writer.write(last_output)
            if preview_state is not None:
                preview_state.publish(last_output, {
                    "frame": frame_count,
                    "fps": round(measured_fps, 2),
                    "sync_skew_ms": None if skew_ms is None else round(skew_ms, 2),
                    "active_cameras": [mappers[index].name for index in selected],
                    "calibration_status": calibration_status,
                })
            if not args.headless:
                cv2.imshow("Three-camera 2D BEV", last_output)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
            next_deadline += frame_interval
            time.sleep(max(0.0, next_deadline - time.monotonic()))
    finally:
        for worker in workers:
            worker.stop()
        if writer is not None:
            writer.release()
        if preview_server is not None:
            preview_server.shutdown()
            preview_server.server_close()
        if preview_thread is not None:
            preview_thread.join(timeout=2.0)
        if not args.headless:
            cv2.destroyAllWindows()

    if args.snapshot and last_output is not None:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.snapshot), last_output):
            raise RuntimeError(f"保存截图失败：{args.snapshot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
