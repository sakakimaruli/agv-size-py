"""
低延迟网络相机 ROI + YOLOv8 检测模块

关键策略：
1. 后台线程持续读取 RTSP，只保留最新帧，丢弃旧帧，降低相机延迟；
2. YOLO 对整张图检测，再按“检测框大部分落入 ROI”过滤检测框；
3. 支持保存最后一帧和 JSON，正式部署时建议关闭窗口显示和频繁保存图片。
"""

from __future__ import annotations

try:
    from timestamp_print import enable_timestamp_print
    enable_timestamp_print()
except Exception:
    pass

import argparse
import json
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# 全局的环境变量设置被移除了，我们改为在连接相机前动态设置


try:
    import cv2
except ImportError as exc:
    raise RuntimeError("缺少 opencv-python，请先执行：pip install opencv-python") from exc

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise RuntimeError("缺少 ultralytics，请先执行：pip install ultralytics") from exc

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "roi_config.json")


def _norm_name(name: Any) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def _as_abs_path(path: str) -> str:
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.join(BASE_DIR, path)


@dataclass
class StationState:
    is_empty_shelf: bool
    raw_empty_shelf: bool
    has_carrier: bool
    has_goods: bool
    consecutive_hit_count: int
    roi: Dict[str, Any]
    detections: List[Dict[str, Any]]
    all_detections_count: int = 0
    filtered_out_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DetectionState:
    ok: bool
    stations: Dict[str, StationState]
    error: str = ""
    frame_age_ms: int = -1
    infer_ms: int = -1
    roi_filter_rule: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CameraYoloDetector:
    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        self.config_path = config_path
        self.config = self._load_config(config_path)

        self.cap: Optional[cv2.VideoCapture] = None
        self.cap_lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.latest_frame: Optional[Any] = None
        self.latest_frame_time = 0.0
        self.reader_thread: Optional[threading.Thread] = None
        self.reader_stop = threading.Event()
        self.reader_started = False

        self.hit_counts: Dict[str, int] = {}
        self.preview_counter = 0
        self.window_enabled = bool(self.config.get("display", {}).get("show_window", False))
        # 渲染基础设施：检测线程只往队列丢帧，主线程负责 imshow/waitKey
        self._display_lock = threading.Lock()
        self._display_queue: "queue.Queue" = queue.Queue(maxsize=2)
        self._window_open = False

        model_path = _as_abs_path(self.config["model"]["path"])
        if not os.path.exists(model_path):
            print(f"未找到 YOLO 模型文件：{model_path}，请确保路径正确")
            raise FileNotFoundError(f"未找到 YOLO 模型文件：{model_path}")
        print(f"[视觉检测模块] 正在加载模型...")
        self.model = YOLO(model_path)
        print("[视觉检测模块] 模型加载完成")

    @staticmethod
    def _load_config(config_path: str) -> Dict[str, Any]:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"未找到配置文件: {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def reload_config(self) -> None:
        old_window_enabled = self.window_enabled
        self.config = self._load_config(self.config_path)
        self.window_enabled = bool(self.config.get("display", {}).get("show_window", old_window_enabled))

    def _camera_source(self) -> Union[str, int]:
        source = self.config.get("camera", {}).get("source", 0)
        if isinstance(source, str) and source.isdigit():
            return int(source)
        return source

    def _create_capture(self) -> Optional[cv2.VideoCapture]:
        camera_cfg = self.config.get("camera", {})
        source = self._camera_source()
        print(f"[视觉检测模块] 正在连接相机... (Source: {source})")

        if isinstance(source, str):
            # 如果是 rtsp 等网络流，使用 FFMPEG；如果是本地文件，使用默认后端
            if source.startswith("rtsp://") or source.startswith("http://") or source.startswith("tcp://"):
                # 仅在明确是网络流时，动态设置低延迟的环境变量
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000|max_delay;500000|fflags;nobuffer|flags;low_delay"
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            else:
                # 如果是本地文件，清除这个环境变量以防干扰
                os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                # 尝试验证文件是否存在
                if not os.path.exists(source):
                    print(f"[Error] 本地视频文件不存在: {source}")
                    return None
                # 在 Ubuntu 下，本地视频最好显式指定后端，或者什么都不加
                cap = cv2.VideoCapture(source, cv2.CAP_ANY)
        else:
            cap = cv2.VideoCapture(source)

        # 这些属性不是所有后端都保证生效，但设置后不会影响正常运行
        buffer_size = int(camera_cfg.get("buffer_size", 1))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
        
        # 仅针对网络推流设置超时，本地文件设置超时有时会导致读取失败
        if isinstance(source, str) and source.startswith(("rtsp://", "http://", "tcp://")):
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(camera_cfg.get("open_timeout_msec", 5000)))
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(camera_cfg.get("read_timeout_msec", 5000)))

        if not cap.isOpened():
            print("[视觉检测模块] 相机连接失败")
            cap.release()
            return None

        print("[视觉检测模块] 相机连接成功")
        return cap

    def _ensure_reader(self) -> bool:
        if self.reader_thread is not None and self.reader_thread.is_alive():
            return True
        self.reader_stop.clear()
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()
        self.reader_started = True
        return True

    def _reader_loop(self) -> None:
        """后台线程持续读取相机，只保留最新帧，防止 RTSP 缓冲导致延迟越来越大。"""
        reconnect_seconds = float(self.config.get("camera", {}).get("reconnect_seconds", 2.0))
        last_fail_print = 0.0

        while not self.reader_stop.is_set():
            try:
                with self.cap_lock:
                    need_open = self.cap is None or not self.cap.isOpened()
                    if need_open:
                        self.cap = self._create_capture()

                if self.cap is None:
                    time.sleep(reconnect_seconds)
                    continue

                ok, frame = self.cap.read()
                if ok and frame is not None:
                    with self.frame_lock:
                        self.latest_frame = frame
                        self.latest_frame_time = time.time()
                    
                    # 如果是本地视频文件，增加微小的延时防止读取过快导致CPU占满，并循环播放
                    if isinstance(self._camera_source(), str) and not self._camera_source().startswith(("rtsp://", "http://", "tcp://")):
                        time.sleep(0.03)
                    continue
                else:
                    # 读取失败或视频结束
                    if isinstance(self._camera_source(), str) and not self._camera_source().startswith(("rtsp://", "http://", "tcp://")):
                        # 本地视频播放结束，重置到开头实现循环播放
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue

                now = time.time()
                if now - last_fail_print > 2:
                    print("[视觉检测模块] 画面读取失败，准备重连")
                    last_fail_print = now
                with self.cap_lock:
                    if self.cap is not None:
                        self.cap.release()
                        self.cap = None
                time.sleep(reconnect_seconds)

            except Exception as exc:
                print(f"[视觉检测模块] 取流线程异常: {exc}")
                with self.cap_lock:
                    if self.cap is not None:
                        self.cap.release()
                        self.cap = None
                time.sleep(reconnect_seconds)

    def _read_latest_frame(self) -> Tuple[Optional[Any], int]:
        self._ensure_reader()
        wait_timeout = float(self.config.get("camera", {}).get("first_frame_timeout", 3.0))
        # 增加初始超时时间，防止视频文件较大或相机连接较慢时误判
        wait_timeout = max(wait_timeout, 10.0) 
        start = time.time()

        while time.time() - start < wait_timeout:
            with self.frame_lock:
                if self.latest_frame is not None:
                    frame = self.latest_frame.copy()
                    age_ms = int((time.time() - self.latest_frame_time) * 1000)
                    return frame, age_ms
            time.sleep(0.02)

        return None, -1

    def _get_roi_polygons(self, frame_shape: Tuple[int, int, int]) -> Dict[str, List[Tuple[int, int]]]:
        h, w = frame_shape[:2]
        rois_cfg = self.config.get("rois", {})
        result = {}
        for name, cfg in rois_cfg.items():
            polygon = cfg.get("polygon", [])
            if not polygon or len(polygon) != 4:
                result[name] = [(0, 0), (w, 0), (w, h), (0, h)]
            else:
                result[name] = [(int(p[0]), int(p[1])) for p in polygon]
        
        # 兼容旧配置
        if not result and "roi" in self.config:
            polygon = self.config["roi"].get("polygon", [])
            if polygon and len(polygon) == 4:
                result["out_station1"] = [(int(p[0]), int(p[1])) for p in polygon]
                
        # 默认返回两个占位
        if not result:
            result["out_station1"] = [(0, 0), (w, 0), (w, h), (0, h)]
            result["out_station2"] = [(0, 0), (w, 0), (w, h), (0, h)]
            
        return result

    def _save_config(self) -> None:
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(self.config, f, ensure_ascii=False, indent=2)
        print(f"[视觉检测模块] 配置已保存")

    def select_roi_interactively(self) -> bool:
        self.reload_config()
        frame, _ = self._read_latest_frame()
        if frame is None:
            print("[视觉检测模块] 未读取到画面，无法框选区域")
            return False
            
        window_name = self.config.get("display", {}).get("window_name", "Camera ROI")
        # 设置窗口属性为可调整大小 (WINDOW_NORMAL) 并且保持比例 (WINDOW_KEEPRATIO)
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        
        # 尝试将窗口大小限制在一个合理的屏幕分辨率内（如 1280x720），防止 4K/8K 图像撑爆屏幕
        h, w = frame.shape[:2]
        max_display_w = 1280
        if w > max_display_w:
            scale = max_display_w / w
            display_w = int(w * scale)
            display_h = int(h * scale)
            cv2.resizeWindow(window_name, display_w, display_h)
        else:
            cv2.resizeWindow(window_name, w, h)
        
        stations = ["out_station1", "out_station2"]
        new_rois = {}
        
        for station in stations:
            print(f"[视觉检测模块] 请为 {station} 点击4个点构成多边形识别区域，画完4个点后按 Space/Enter 确认，按 r 重新画当前区域，按 Esc 取消")
            points = []
            
            def mouse_callback(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    if len(points) < 4:
                        # OpenCV 内部在 WINDOW_NORMAL 下会处理点击坐标映射，直接记录即可
                        points.append((x, y))
                        
            cv2.setMouseCallback(window_name, mouse_callback)
            
            while True:
                display_frame = frame.copy()
                
                # 绘制已完成的区域
                for s_name, s_cfg in new_rois.items():
                    poly = np.array(s_cfg["polygon"], dtype=np.int32)
                    cv2.polylines(display_frame, [poly], isClosed=True, color=(255, 0, 0), thickness=2)
                    cv2.putText(display_frame, s_name, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

                for p in points:
                    cv2.circle(display_frame, p, 5, (0, 0, 255), -1)
                if len(points) > 1:
                    for i in range(len(points) - 1):
                        cv2.line(display_frame, points[i], points[i+1], (0, 255, 0), 2)
                if len(points) == 4:
                    cv2.line(display_frame, points[3], points[0], (0, 255, 0), 2)
                    cv2.putText(display_frame, station, points[0], cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                    # 提示文字稍微放大一点，防止高分辨率下看不清
                    cv2.putText(display_frame, "Press Space/Enter to confirm, 'r' to redraw", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                    
                cv2.imshow(window_name, display_frame)
                key = cv2.waitKey(20) & 0xFF
                
                if len(points) == 4 and (key == 13 or key == 32):  # Enter or Space
                    print(f"[视觉检测模块] {station} 区域已确认")
                    break
                elif key == ord('r') or key == ord('R'):
                    print(f"[视觉检测模块] 重新绘制 {station} 区域")
                    points.clear()
                elif key == 27:  # Esc
                    print("[视觉检测模块] 已取消区域选择")
                    cv2.destroyWindow(window_name)
                    return False
                    
            new_rois[station] = {"polygon": points}
            
        cv2.destroyWindow(window_name)
        self.config["rois"] = new_rois
        if "roi" in self.config:
            del self.config["roi"]
        self._save_config()
        print(f"[视觉检测模块] 新识别区域已更新: {new_rois}")
        return True

    def check_once(self) -> DetectionState:
        try:
            self.reload_config()
            frame, frame_age_ms = self._read_latest_frame()
            if frame is None:
                self.hit_counts.clear()
                return DetectionState(False, {}, "camera_frame_read_failed")

            roi_polygons = self._get_roi_polygons(frame.shape)
            station_masks = {}
            station_areas = {}
            
            for st_name, poly in roi_polygons.items():
                polygon_np = np.array(poly, dtype=np.int32)
                roi_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                cv2.fillPoly(roi_mask, [polygon_np], 255)
                station_masks[st_name] = (polygon_np, roi_mask)
                station_areas[st_name] = np.count_nonzero(roi_mask)

            model_cfg = self.config.get("model", {})
            logic_cfg = self.config.get("logic", {})

            predict_kwargs = {
                "conf": float(model_cfg.get("conf", 0.2)),
                "iou": float(model_cfg.get("iou", 0.45)),
                "imgsz": int(model_cfg.get("imgsz", 960)),
                "verbose": False,
            }
            device = str(model_cfg.get("device", "")).strip()
            if device:
                predict_kwargs["device"] = device
            half = bool(model_cfg.get("half", False))
            if half:
                predict_kwargs["half"] = True

            t0 = time.time()
            results = self.model.predict(frame, **predict_kwargs)
            infer_ms = int((time.time() - t0) * 1000)
            result = results[0]
            names = getattr(result, "names", None) or getattr(self.model, "names", {})

            detections: List[Dict[str, Any]] = []
            empty_shelf_classes = {_norm_name(c) for c in logic_cfg.get("empty_shelf_classes", [])}
            carrier_classes = {_norm_name(c) for c in logic_cfg.get("carrier_classes", [])}
            goods_classes = {_norm_name(c) for c in logic_cfg.get("goods_classes", [])}

            # ROI 过滤策略：只保留“检测框自身大部分落入 ROI”的目标。
            # overlap_box_ratio = 检测框有多少比例在 ROI 内。
            # 例如 0.70 表示检测框 70% 以上面积必须在 ROI 内，只有一点点伸进 ROI 不会被保留。
            min_overlap_box_ratio = float(logic_cfg.get("min_overlap_box_ratio", 0.70))
            min_overlap_roi_ratio = float(logic_cfg.get("min_overlap_roi_ratio", 0.0))
            allow_center_in_roi = bool(logic_cfg.get("allow_center_in_roi", False))
            roi_filter_rule = (
                f"box_overlap>={min_overlap_box_ratio:.2f}"
                + (f" or roi_overlap>={min_overlap_roi_ratio:.2f}" if min_overlap_roi_ratio > 0 else "")
                + (" or center_in_roi" if allow_center_in_roi else "")
            )

            station_states_dict = {}
            for st_name in roi_polygons:
                if st_name not in self.hit_counts:
                    self.hit_counts[st_name] = 0
                station_states_dict[st_name] = {
                    "has_empty_shelf_class": False,
                    "has_carrier": False,
                    "has_goods": False,
                    "detections": [],
                    "all_detections_count": 0,
                    "filtered_out_count": 0,
                }

            if result.boxes is not None:
                for box in result.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    cls_name = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(cls_id)
                    cls_norm = _norm_name(cls_name)
                    bx1, by1, bx2, by2 = [float(v) for v in box.xyxy[0].tolist()]

                    cx = (bx1 + bx2) / 2.0
                    cy = (by1 + by2) / 2.0
                    
                    bx1_int = max(0, int(round(bx1)))
                    by1_int = max(0, int(round(by1)))
                    bx2_int = min(frame.shape[1], int(round(bx2)))
                    by2_int = min(frame.shape[0], int(round(by2)))
                    box_area = max(1.0, (bx2 - bx1) * (by2 - by1))

                    for st_name, (polygon_np, roi_mask) in station_masks.items():
                        station_states_dict[st_name]["all_detections_count"] += 1
                        
                        center_in_roi = cv2.pointPolygonTest(polygon_np, (cx, cy), False) >= 0

                        if bx2_int > bx1_int and by2_int > by1_int:
                            box_roi_mask = roi_mask[by1_int:by2_int, bx1_int:bx2_int]
                            inter_area = float(np.count_nonzero(box_roi_mask))
                        else:
                            inter_area = 0.0

                        roi_area = max(1.0, float(station_areas[st_name]))
                        overlap_box_ratio = inter_area / box_area
                        overlap_roi_ratio = inter_area / roi_area

                        in_roi = (overlap_box_ratio >= min_overlap_box_ratio)
                        if min_overlap_roi_ratio > 0:
                            in_roi = in_roi or (overlap_roi_ratio >= min_overlap_roi_ratio)
                        if allow_center_in_roi:
                            in_roi = in_roi or center_in_roi

                        if not in_roi:
                            station_states_dict[st_name]["filtered_out_count"] += 1
                            continue

                        poly_x_coords = [p[0] for p in roi_polygons[st_name]]
                        poly_y_coords = [p[1] for p in roi_polygons[st_name]]
                        roi_x1, roi_y1 = min(poly_x_coords), min(poly_y_coords)

                        full_box = [int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2))]
                        roi_box = [
                            int(round(bx1 - roi_x1)),
                            int(round(by1 - roi_y1)),
                            int(round(bx2 - roi_x1)),
                            int(round(by2 - roi_y1)),
                        ]
                        
                        station_states_dict[st_name]["detections"].append(
                            {
                                "class_id": cls_id,
                                "class_name": cls_name,
                                "confidence": round(conf, 4),
                                "bbox_xyxy_full_image": full_box,
                                "bbox_xyxy_roi": roi_box,
                                "center_xy_full_image": [int(round(cx)), int(round(cy))],
                                "overlap_box_ratio": round(overlap_box_ratio, 4),
                                "overlap_roi_ratio": round(overlap_roi_ratio, 4),
                            }
                        )

                        if cls_norm in empty_shelf_classes:
                            station_states_dict[st_name]["has_empty_shelf_class"] = True
                        if cls_norm in carrier_classes:
                            station_states_dict[st_name]["has_carrier"] = True
                        if cls_norm in goods_classes:
                            station_states_dict[st_name]["has_goods"] = True

            required = max(1, int(logic_cfg.get("require_consecutive_frames", 3)))
            
            stations_res = {}
            for st_name, st_data in station_states_dict.items():
                raw_empty_shelf = bool(st_data["has_empty_shelf_class"] or (st_data["has_carrier"] and not st_data["has_goods"]))
                self.hit_counts[st_name] = self.hit_counts[st_name] + 1 if raw_empty_shelf else 0
                is_empty_shelf = self.hit_counts[st_name] >= required

                stations_res[st_name] = StationState(
                    is_empty_shelf=is_empty_shelf,
                    raw_empty_shelf=raw_empty_shelf,
                    has_carrier=st_data["has_carrier"],
                    has_goods=st_data["has_goods"],
                    consecutive_hit_count=self.hit_counts[st_name],
                    roi={"polygon": roi_polygons[st_name]},
                    detections=st_data["detections"],
                    all_detections_count=st_data["all_detections_count"],
                    filtered_out_count=st_data["filtered_out_count"]
                )

            state = DetectionState(
                ok=True,
                stations=stations_res,
                frame_age_ms=frame_age_ms,
                infer_ms=infer_ms,
                roi_filter_rule=roi_filter_rule,
            )
            self._write_last_result(state)
            self._draw_and_optionally_show(frame, state)
            return state

        except Exception as exc:
            self.hit_counts.clear()
            print(f"[视觉检测模块] 运行异常: {exc}")
            return DetectionState(False, {}, str(exc))

    def _write_last_result(self, state: DetectionState) -> None:
        logic_cfg = self.config.get("logic", {})
        if logic_cfg.get("save_last_result_json", True):
            path = _as_abs_path(logic_cfg.get("last_result_json_path", "last_yolo_result.json"))
            with open(path, "w", encoding="utf-8") as f:
                json.dump(state.to_dict(), f, ensure_ascii=False, indent=2)

    def _draw_and_optionally_show(self, frame: Any, state: DetectionState) -> None:
        logic_cfg = self.config.get("logic", {})
        any_empty_shelf = False
        
        for st_name, st_state in state.stations.items():
            if st_state.is_empty_shelf:
                any_empty_shelf = True
                
            if not st_state.roi or "polygon" not in st_state.roi:
                continue
            
            polygon_np = np.array(st_state.roi["polygon"], dtype=np.int32)
            cv2.polylines(frame, [polygon_np], isClosed=True, color=(0, 255, 255), thickness=2)
            
            x1, y1 = st_state.roi["polygon"][0]
            label = f"{st_name} empty={st_state.is_empty_shelf} hit={st_state.consecutive_hit_count}"
            cv2.putText(frame, label, (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            for det in st_state.detections:
                bx1, by1, bx2, by2 = det["bbox_xyxy_full_image"]
                cls_name = det["class_name"]
                conf = det["confidence"]
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                cv2.putText(frame, f"{cls_name} {conf:.2f}", (bx1, max(25, by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if logic_cfg.get("save_preview", False):
            every_n = max(1, int(logic_cfg.get("save_preview_every_n", 10)))
            self.preview_counter += 1
            if self.preview_counter % every_n == 0 or any_empty_shelf:
                preview_path = _as_abs_path(logic_cfg.get("preview_path", "last_detection.jpg"))
                cv2.imwrite(preview_path, frame)

        with self._display_lock:
            enabled = self.window_enabled
        if enabled and frame is not None:
            # cv2.imshow/waitKey 必须在主线程调用，子线程只往队列丢帧
            payload = (frame.copy(), state)
            try:
                self._display_queue.put_nowait(payload)
            except queue.Full:
                try:
                    self._display_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._display_queue.put_nowait(payload)
                except queue.Full:
                    pass

    def run_render_loop(self) -> None:
        """主线程渲染循环：从队列取帧并显示，处理键盘事件。
        必须从主线程调用，因为 cv2.imshow/waitKey/namedWindow 在子线程中调用会段错误。
        按站位拆成独立窗口，避免多线程共享同一窗口资源。
        """
        display_cfg = self.config.get("display", {})
        base_window_name = display_cfg.get("window_name", "Camera ROI")
        select_key = ord(str(display_cfg.get("select_roi_key", "s"))[0])
        quit_key = ord(str(display_cfg.get("quit_key", "q"))[0])
        max_display_w = 1280
        try:
            while True:
                with self._display_lock:
                    enabled = self.window_enabled
                if not enabled:
                    if self._window_open:
                        cv2.destroyAllWindows()
                        self._window_open = False
                    key = cv2.waitKey(100) & 0xFF
                    if key == select_key:
                        self.select_roi_interactively()
                    continue
                try:
                    frame, state = self._display_queue.get(timeout=0.1)
                except queue.Empty:
                    key = cv2.waitKey(50) & 0xFF
                    if key == select_key:
                        self.select_roi_interactively()
                    elif key == quit_key:
                        with self._display_lock:
                            self.window_enabled = False
                        cv2.destroyAllWindows()
                        self._window_open = False
                    continue
                drawn = False
                for st_name, st_state in state.stations.items():
                    wname = f"{base_window_name} - {st_name}"
                    view = frame.copy()
                    poly = np.array(st_state.roi["polygon"], dtype=np.int32)
                    cv2.polylines(view, [poly], True, (0, 255, 255), 2)
                    x1, y1 = st_state.roi["polygon"][0]
                    cv2.putText(
                        view,
                        f"{st_name} empty={st_state.is_empty_shelf} hit={st_state.consecutive_hit_count}",
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                    )
                    for det in st_state.detections:
                        bx1, by1, bx2, by2 = det["bbox_xyxy_full_image"]
                        cv2.rectangle(view, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                        cv2.putText(
                            view,
                            f"{det['class_name']} {det['confidence']:.2f}",
                            (bx1, max(25, by1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                        )
                    cv2.namedWindow(wname, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    h, w = view.shape[:2]
                    if w > max_display_w:
                        s = max_display_w / w
                        cv2.resizeWindow(wname, int(w * s), int(h * s))
                    else:
                        cv2.resizeWindow(wname, w, h)
                    cv2.imshow(wname, view)
                    drawn = True
                if drawn:
                    self._window_open = True
                key = cv2.waitKey(1) & 0xFF
                if key == select_key:
                    self.select_roi_interactively()
                elif key == quit_key:
                    with self._display_lock:
                        self.window_enabled = False
                    cv2.destroyAllWindows()
                    self._window_open = False
        finally:
            cv2.destroyAllWindows()
            self._window_open = False

    def release(self) -> None:
        self.reader_stop.set()
        if self.reader_thread is not None and self.reader_thread.is_alive():
            self.reader_thread.join(timeout=2.0)
        with self.cap_lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def close(self) -> None:
        self.release()
        cv2.destroyAllWindows()


_detector_singleton: Optional[CameraYoloDetector] = None


def get_detector(config_path: str = DEFAULT_CONFIG_PATH) -> CameraYoloDetector:
    global _detector_singleton
    if _detector_singleton is None:
        _detector_singleton = CameraYoloDetector(config_path=config_path)
    return _detector_singleton


def main() -> None:
    parser = argparse.ArgumentParser(description="视觉检测测试工具")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="配置文件路径")
    parser.add_argument("--select-roi", action="store_true", help="打开一帧画面，用鼠标框选区域并保存")
    parser.add_argument("--check", action="store_true", help="连续检测并显示判断结果")
    args = parser.parse_args()

    detector = CameraYoloDetector(config_path=args.config)
    try:
        if args.select_roi:
            detector.select_roi_interactively()
            return
        if args.check:
            print("[Test] 开始连续检测，按 Ctrl+C 结束")
            while True:
                state = detector.check_once()
                # 隐藏冗长的 JSON 输出，只输出核心状态
                if not state.ok:
                    print(f"ok=False error={state.error}")
                else:
                    status_strs = []
                    for name, st in state.stations.items():
                        status_strs.append(f"[{name}] empty={st.is_empty_shelf} hit={st.consecutive_hit_count}")
                    print(f"ok=True " + " | ".join(status_strs))
                time.sleep(0.1)
            
        print("请使用 --check 或 --select-roi")
    finally:
        detector.close()


if __name__ == "__main__":
    main()
