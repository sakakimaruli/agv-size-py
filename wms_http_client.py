from timestamp_print import enable_timestamp_print, log_business_event
enable_timestamp_print()

import json
import urllib.request
import urllib.error
import time
from datetime import datetime

# WmsHttpClient 目标服务器配置
CLIENT_IP = "127.0.0.1"
CLIENT_PORT = 8088
CLIENT_URL = f"http://{CLIENT_IP}:{CLIENT_PORT}/api/agv/recognition"


def send_outbound_result(task_data):
    """WmsHttpClient: 当识别为空货架时，上发 HTTP 请求。返回 True/False 表示是否发送成功。"""
    payload = {
        "warehouse_id": task_data.get("warehouse_id", ""),
        "station_id": task_data.get("station_id", ""),
        "station_type": "Out",
        "upload_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
        "has_carrier": True,
        "has_goods": False,
        "id": task_data.get("id", "")
    }

    print("[HttpClient] 准备上发识别结果:")
    json_str = json.dumps(payload, ensure_ascii=False, indent=4)
    print(json_str)
    
    # 记录上发 JSON 到核心日志文件中
    log_business_event(f"[HttpClient] 准备上发识别结果:\n{json_str}")

    # 本地留痕，便于排查到底有没有触发上发
    try:
        with open("outbound_result_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[HttpClient] 写入本地上发日志失败: {e}")

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        CLIENT_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    retry_delay = 2.0
    attempt = 1

    # 无限重试循环，直到上发成功
    while True:
        try:
            # 设定超时判断时间为 5 秒
            with urllib.request.urlopen(req, timeout=5.0) as response:
                res_body = response.read().decode("utf-8")
                print(f"[HttpClient] 状态上报成功。响应: {res_body}")
                return True
        except urllib.error.URLError as e:
            print(f"[HttpClient] (尝试 {attempt}) 状态上报失败。错误: {e}。等待 {retry_delay} 秒后重试...")
        except Exception as e:
            print(f"[HttpClient] (尝试 {attempt}) 状态上报异常。错误: {e}。等待 {retry_delay} 秒后重试...")
        
        # 失败后等待 2 秒再次尝试
        time.sleep(retry_delay)
        attempt += 1
