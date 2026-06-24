from timestamp_print import enable_timestamp_print, log_business_event
enable_timestamp_print()

import cv2
import json
import os
import threading
import time
from typing import Any, Dict, Optional

# 导入分离出去的模块
from wms_http_server import run_server
from wms_http_client import send_outbound_result
from camera_detector import get_detector

# ================= 配置参数 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 把 main.py 所在目录固定为工作目录，后续所有相对路径都基于此目录
os.chdir(BASE_DIR)
DATA_FILE = os.path.join(BASE_DIR, "task_data.json")

# 录像保存目录与保留天数（超过 RECORD_MAX_AGE_DAYS 天的录像会被自动清理）
RECORD_DIR = os.path.join(BASE_DIR, "ideo-record")
RECORD_MAX_AGE_DAYS = 2
os.makedirs(RECORD_DIR, exist_ok=True)

# 程序启动时是否恢复上一次未完成任务。
AUTO_RESUME_SAVED_TASK = False

# 收到 ID 后延迟多久开始检测
START_DETECT_DELAY_SEC = 2.0
# 识别为空货架后延迟多久上发
UPLOAD_DELAY_SEC = 1.0
# 检测循环间隔
DETECT_LOOP_INTERVAL_SEC = 0.1
# ===========================================

# 全局状态，针对多出库位分离存储
current_tasks: Dict[str, Dict[str, Any]] = {}

# 每个出库位维护自己的线程和停止事件
station_threads: Dict[str, threading.Thread] = {}
station_stop_events: Dict[str, threading.Event] = {
    "out_station1": threading.Event(),
    "out_station2": threading.Event()
}
# 使用 RLock 允许同一线程重入，保护字典和文件读写的绝对安全
thread_lock = threading.RLock()
# 添加一个全局推理锁，防止两个线程同时调用YOLO推理导致显存OOM或冲突
infer_lock = threading.Lock()

# WMS 下发的 station_id -> 本系统出库位名称 的映射表。
# 实际生效值由 load_station_mapping() 从 roi_config.json 的 station_mapping 字段加载，
# 下面这组是兜底默认值，确保即使配置文件缺失也不会拒收任务。
STATION_MAPPING_CONFIG_PATH = os.path.join(BASE_DIR, "roi_config.json")
station_mapping: Dict[str, str] = {
    "01": "out_station1",
    "02": "out_station2",
}


def load_task_data() -> None:
    """从本地文件加载上次保存的 ID 数据。"""
    global current_tasks
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                current_tasks = json.load(f)
            print(f"[Info] 已加载上次保存的任务数据: {current_tasks}")
        except Exception as e:
            current_tasks = {}
            print(f"[Error] 加载任务数据失败: {e}")


def save_task_data() -> None:
    """将当前所有的 ID 数据保存到本地文件。"""
    with thread_lock:
        try:
            with open(DATA_FILE, "w", encoding="utf-8") as f:
                json.dump(current_tasks, f, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"[Error] 保存任务数据失败: {e}")


def clear_task_data(station_name: str) -> None:
    """任务完成后清空该站点的本地保存 ID 数据。"""
    global current_tasks
    with thread_lock:
        if station_name in current_tasks:
            del current_tasks[station_name]
            save_task_data()
            print(f"[Info] 已清空任务数据: {station_name}")


# ================= 录像清理 =================
def cleanup_old_recordings(max_age_days: float = RECORD_MAX_AGE_DAYS,
                           record_dir: str = RECORD_DIR) -> None:
    """删除 record_dir 下修改时间超过 max_age_days 天的 .mp4 录像文件。
    多个线程并发调用是安全的：被其他线程先删掉的文件会被忽略。
    """
    if not os.path.isdir(record_dir):
        return
    now = time.time()
    max_age_sec = float(max_age_days) * 24.0 * 3600.0
    deleted = 0
    for name in os.listdir(record_dir):
        if not name.lower().endswith(".mp4"):
            continue
        path = os.path.join(record_dir, name)
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        if now - mtime > max_age_sec:
            try:
                os.remove(path)
                deleted += 1
            except OSError as e:
                print(f"[Warn] 删除过期录像失败: {path} -> {e}")
    if deleted:
        print(f"[Info] 已清理 {deleted} 个超过 {max_age_days} 天的录像 (目录: {record_dir})")


# ================= YOLO 相机识别部分 =================
def check_camera_state(station_name: str) -> bool:
    """
    调用 camera_detector.py 中的低延迟相机 + YOLO + ROI 检测逻辑。

    参数:
        station_name: "out_station1" 或 "out_station2"
    返回:
        True  = 当前 ROI 区域识别为空货架 Shelf，触发上发
        False = 未识别为空货架，继续循环检测
    """
    try:
        detector = get_detector()
        # 加锁确保同一时间只有一个线程在利用显卡进行 YOLO 推理
        with infer_lock:
            state = detector.check_once()

        if not state.ok:
            return False

        # 获取对应出库位的状态
        st_state = state.stations.get(station_name)
        if st_state:
            return st_state.is_empty_shelf
            
        return False

    except Exception as e:
        print(f"[Error] YOLO检测异常: {e}")
        return False
# ====================================================


def detection_task(task_data: Dict[str, Any], stop_ev: threading.Event, station_name: str) -> None:
    """
    独立检测线程：
    1. 收到一个 ID 后启动；
    2. 循环检测对应出库位状态；
    3. 识别为空货架后上发一次结果；
    4. 上发完成后退出线程；
    5. 主 HTTP Server 继续等待下一次 WMS 下发数据。
    """
    task_id = task_data.get("id")
    station_id = task_data.get("station_id")
    msg = f"[{station_name} Thread] 接收到ID [{task_id}] (station_id: {station_id})，启动检测线程..."
    print(msg)
    log_business_event(msg)

    video_writer = None
    video_path = None

    try:
        # ========== 录像功能 ==========
        detector = get_detector()
        try:
            # 每次开录前先清理过期录像，避免长期运行后占满磁盘
            cleanup_old_recordings()
            # 等待相机首帧就绪
            frame, _ = detector._read_latest_frame()
            if frame is not None:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                video_path = os.path.join(RECORD_DIR, f"{station_name}_{timestamp}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                h, w = frame.shape[:2]
                video_writer = cv2.VideoWriter(video_path, fourcc, 10.0, (w, h))
                print(f"[{station_name} Thread] 开始录像: {video_path}")
        except Exception as e:
            print(f"[{station_name} Thread] 录像初始化失败: {e}")
        # ==============================

        if stop_ev.wait(START_DETECT_DELAY_SEC):
            print(f"[{station_name} Thread] ID [{task_id}] 检测开始前收到新任务，当前线程退出。")
            return

        print(f"[{station_name} Thread] 正在循环检测识别区域状态 [{task_id}]...")

        while not stop_ev.is_set():
            is_empty_shelf = check_camera_state(station_name)

            # 写入当前帧到录像
            if video_writer:
                try:
                    with detector.frame_lock:
                        if detector.latest_frame is not None:
                            video_writer.write(detector.latest_frame.copy())
                except Exception:
                    pass

            if is_empty_shelf:
                print(f"[{station_name} Thread] ID [{task_id}] 识别到空货架 Shelf，延迟 {UPLOAD_DELAY_SEC:.1f} 秒后上发请求...")

                if stop_ev.wait(UPLOAD_DELAY_SEC):
                    print(f"[{station_name} Thread] ID [{task_id}] 上发延迟期间收到新任务或停止指令，取消上发，线程退出。")
                    return

                # 上发 HTTP 请求 (内部会无限重试，直到成功或外部中断)
                upload_ok = send_outbound_result(task_data)

                # 任务成功上发完成后清空本站点的持久化数据
                clear_task_data(station_name)

                print(f"[{station_name} Thread] ID [{task_id}] 上发完成，当前检测线程退出。")
                break

            time.sleep(DETECT_LOOP_INTERVAL_SEC)
            
    except Exception as e:
        print(f"[{station_name} Thread] [Error] 线程发生未捕获异常退出: {e}")
        log_business_event(f"[{station_name} Thread] [Error] 异常退出: {e}")
    finally:
        # ========== 兜底清理资源 ==========
        if video_writer:
            video_writer.release()
            print(f"[{station_name} Thread] 录像已保存: {video_path}")
        print(f"[{station_name} Thread] 生命周期结束，线程退出 [{task_id}]。")


def load_station_mapping() -> None:
    """从 roi_config.json 中读取 station_mapping 字段，覆盖全局 station_mapping。

    配置格式示例:
        "station_mapping": {
            "01": "out_station1",
            "AA": "out_station2"
        }
    key   = WMS 端下发的 station_id（字符串）
    value = 本系统内的出库位名称，必须是 station_stop_events 中已存在的 key

    加载失败 / 字段缺失 / 全部条目非法时，保留兜底默认映射，不影响主流程。
    """
    global station_mapping
    try:
        with open(STATION_MAPPING_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except FileNotFoundError:
        print(f"[Warn] 找不到 {STATION_MAPPING_CONFIG_PATH}，保持默认 station_mapping: {station_mapping}")
        return
    except Exception as e:
        print(f"[Warn] 读取 {STATION_MAPPING_CONFIG_PATH} 失败: {e}，保持默认 station_mapping: {station_mapping}")
        return

    raw = cfg.get("station_mapping")
    if not isinstance(raw, dict) or not raw:
        print(f"[Warn] roi_config.json 中缺少 station_mapping 字段，保持默认: {station_mapping}")
        return

    valid_stations = set(station_stop_events.keys())
    cleaned: Dict[str, str] = {}
    for sid, sname in raw.items():
        sid_str = str(sid).strip()
        sname_str = str(sname).strip()
        if not sid_str or not sname_str:
            print(f"[Warn] station_mapping 存在空键或空值，已忽略: {sid!r} -> {sname!r}")
            continue
        if sname_str not in valid_stations:
            print(
                f"[Warn] station_mapping 中 {sid_str!r} -> {sname_str!r} 的目标站位不存在 "
                f"(合法值: {sorted(valid_stations)})，已忽略"
            )
            continue
        cleaned[sid_str] = sname_str

    if not cleaned:
        print(f"[Warn] station_mapping 校验后无有效条目，保持默认: {station_mapping}")
        return

    station_mapping = cleaned
    print(f"[Info] 已加载 station_mapping: {station_mapping}")


def handle_new_id(data: Dict[str, Any]) -> None:
    """处理 WMSHttpServer 接收到的新 ID 数据。"""
    global current_tasks

    with thread_lock:
        new_id = data.get("id")
        station_id = data.get("station_id")

        if new_id is None or station_id is None:
            print(f"[Warn] 数据缺少 id 或 station_id 字段: {data}")
            return

        # 从 station_mapping 配置中查找出库位，未配置则忽略
        station_id_str = str(station_id).strip()
        station_name = station_mapping.get(station_id_str)
        if station_name is None:
            print(
                f"[Warn] 收到未配置的 station_id [{station_id_str}]，任务将被忽略。"
                f"当前 station_mapping: {station_mapping}"
            )
            return
            
        msg = f"[Main] 收到新的 WMS 任务 ID [{new_id}]，分配给出库位: {station_name}"
        print(msg)
        log_business_event(msg)

        # 1. 替换并保存最新的 ID 数据 (独立存储)
        current_tasks[station_name] = data
        save_task_data()

        # 2. 检查是否有该站点的旧线程在活跃，有则结束它
        old_thread = station_threads.get(station_name)
        stop_ev = station_stop_events[station_name]
        
        if old_thread is not None and old_thread.is_alive():
            print(f"[Main] {station_name} 收到新 ID，正在中断并关闭旧检测线程...")
            stop_ev.set()  # 发送停止信号
            # 阻塞等待，确保旧线程完全退出，保证资源不泄露，且严格满足单站单线程互斥
            old_thread.join(timeout=10.0)
            if old_thread.is_alive():
                print(f"[Warn] {station_name} 旧检测线程 10 秒内未完全退出。由于超时限制，将强行剥离管理权。")

        # 3. 确认旧线程退出后，带着新 ID 开启该出库位的新线程
        stop_ev.clear()
        new_thread = threading.Thread(
            target=detection_task,
            args=(data, stop_ev, station_name),
            name=f"Thread-{station_name}",
            daemon=True,
        )
        station_threads[station_name] = new_thread
        new_thread.start()


if __name__ == "__main__":
    load_task_data()
    load_station_mapping()
    cleanup_old_recordings()

    if current_tasks:
        if AUTO_RESUME_SAVED_TASK:
            for station_name, task_data in current_tasks.items():
                print(f"[Info] 恢复对已保存 ID [{task_data.get('id')}] 的检测 (出库位: {station_name})")
                stop_ev = station_stop_events[station_name]
                stop_ev.clear()
                new_thread = threading.Thread(
                    target=detection_task,
                    args=(task_data, stop_ev, station_name),
                    name=f"Thread-{station_name}",
                    daemon=True,
                )
                station_threads[station_name] = new_thread
                new_thread.start()
        else:
            print("[Info] 检测到上次保存的任务数据，本次不自动恢复，清空后等待新的 WMS 下发数据。")
            current_tasks.clear()
            save_task_data()

    print("[Main] 程序启动完成，等待 WMS 下发数据...")

    detector = get_detector()

    server_thread = threading.Thread(
        target=run_server,
        args=(handle_new_id,),
        name="WmsHttpServer",
        daemon=True,
    )
    server_thread.start()

    try:
        # OpenCV 的 HighGUI 必须在主线程调用，主线程专职负责可视化渲染
        detector.run_render_loop()
    except KeyboardInterrupt:
        print("\n[Info] 主程序正在退出，清理线程资源...")
        for station_name, stop_ev in station_stop_events.items():
            stop_ev.set()
            thread = station_threads.get(station_name)
            if thread and thread.is_alive():
                thread.join(timeout=5.0)
