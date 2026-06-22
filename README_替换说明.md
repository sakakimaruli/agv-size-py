# 替换说明

本补丁实现：

1. 程序启动后等待 WMS 下发 ID；
2. 收到 ID 后启动独立检测线程；
3. 检测 ROI 内空货架 Shelf；
4. 上发一次出库识别结果；
5. 上发完成后检测线程退出；
6. 主 HTTP 服务继续等待下一次 WMS 下发数据；
7. 所有 print 输出自动加时间戳；
8. camera_yolo_detector.py 使用低延迟取流 + 整图检测 + ROI 大部分重叠过滤。

## 替换命令

```bash
cd ~/agv-size-cpp/agvsizepy/yolo_roi_integration

cp main.py main_backup_before_wait_next.py
cp camera_yolo_detector.py camera_yolo_detector_backup_before_wait_next.py
cp wms_http_client.py wms_http_client_backup_before_wait_next.py
cp wms_http_server.py wms_http_server_backup_before_wait_next.py

# 把本补丁目录里的文件复制到当前目录
cp /补丁路径/main.py ./main.py
cp /补丁路径/camera_yolo_detector.py ./camera_yolo_detector.py
cp /补丁路径/timestamp_print.py ./timestamp_print.py
cp /补丁路径/wms_http_client.py ./wms_http_client.py
cp /补丁路径/wms_http_server.py ./wms_http_server.py
```

## 配置建议

如果你已有可用的 roi_yolo_config.json，可以不覆盖。只需确认 logic 中包含：

```json
"min_overlap_box_ratio": 0.7,
"min_overlap_roi_ratio": 0.0,
"allow_center_in_roi": false
```

## 运行

```bash
python3 main.py
```

## 查看本地上发记录

```bash
tail -f outbound_result_log.jsonl
```
