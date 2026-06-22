from timestamp_print import enable_timestamp_print
enable_timestamp_print()

import http.server
import json

# WmsHttpServer 监听配置
SERVER_IP = "0.0.0.0"
SERVER_PORT = 24249

# 全局回调函数，用于处理接收到的新 ID
on_new_id_received = None


class WmsHttpRequestHandler(http.server.BaseHTTPRequestHandler):
    """WmsHttpServer 请求处理类。"""

    def do_POST(self):
        if self.path == "/api/agv/id":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")

            try:
                data = json.loads(body)
                print(f"[HttpServer] 收到 WMS 下发数据: {data}")

                if "id" not in data:
                    raise ValueError("Missing 'id' field")

                if on_new_id_received:
                    on_new_id_received(data)

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                res = {"success": True, "message": ""}
                self.wfile.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))

            except (json.JSONDecodeError, ValueError) as e:
                print(f"[HttpServer] 数据解析失败: {e}")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                res = {"success": False, "message": "Invalid data"}
                self.wfile.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))
        else:
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            res = {"status": "Not Found"}
            self.wfile.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))

    def log_message(self, format, *args):
        # 屏蔽默认 HTTP 访问日志，避免刷屏
        pass


def run_server(callback):
    global on_new_id_received
    on_new_id_received = callback

    server_address = (SERVER_IP, SERVER_PORT)
    httpd = http.server.ThreadingHTTPServer(server_address, WmsHttpRequestHandler)
    print(f"[Info] WmsHttpServer 启动成功，监听 {SERVER_IP}:{SERVER_PORT}/api/agv/id")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Info] 服务器正在关闭...")
        httpd.server_close()
        raise
