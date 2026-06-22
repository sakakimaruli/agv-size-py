#!/bin/bash

echo "=== 开始进行代码混淆 ==="

# 1. 安装最新的 pyarmor 工具
pip install pyarmor

# 2. 清理之前可能存在的构建目录
rm -rf dist/

# 3. 对项目中的核心 Python 文件进行混淆
# 生成的加密代码会统一输出到 dist/ 目录下
pyarmor gen -O dist main.py camera_detector.py timestamp_print.py wms_http_server.py wms_http_client.py

# 4. 拷贝不可缺少的静态配置文件和模型权重到混淆目录
# 这样 dist 目录就是一个完整可独立运行的项目了
cp roi_config.json dist/

# 注意：这里假设你的模型在 weights 目录下，如果你的模型在别的地方（如 best.pt），请修改下面的拷贝路径
if [ -d "weights" ]; then
    cp -r weights dist/
fi

echo "=== 混淆完成！ ==="
echo "加密后的项目已保存在当前目录的 dist/ 文件夹中。"
echo "请进入 dist 目录运行测试："
echo "cd dist && python3 main.py"