"""统一给 print 输出增加时间戳。
导入并调用 enable_timestamp_print() 后，当前进程里所有 print 都会自动带时间戳。
"""
from __future__ import annotations

import builtins
import os
import threading
from datetime import datetime

_PRINT_LOCK = threading.Lock()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)  # 将文件所在的目录设为工作目录
LOG_FILE = os.path.join(os.getcwd(), "agv_running.log")  # 将日志文件置于工作目录下


def enable_timestamp_print() -> None:
    """把内置 print 替换成带时间戳的 print；重复调用不会重复加时间戳。"""
    current_print = builtins.print
    if getattr(current_print, "_timestamp_enabled", False):
        return

    original_print = current_print

    def timestamp_print(*args, **kwargs):
        kwargs.setdefault("flush", True)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        with _PRINT_LOCK:
            original_print(ts, *args, **kwargs)

    timestamp_print._timestamp_enabled = True  # type: ignore[attr-defined]
    builtins.print = timestamp_print


def log_business_event(msg: str) -> None:
    """专门用于记录关键业务节点到日志文件"""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{ts} {msg}\n")
    except Exception:
        pass
