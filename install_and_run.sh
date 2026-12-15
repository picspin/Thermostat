#!/bin/bash

echo "MR热测量系统 - 安装和运行脚本"
echo "=============================="

# CI 只验证了 3.11。这里拒绝更低版本，更高版本不假装已经测过。
python_is_311_or_newer() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'
}

if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到 Python。请安装 Python 3.11 或更高版本。CI 只验证了 3.11。"
    exit 1
fi

if ! python_is_311_or_newer python3; then
    echo "错误: 需要 Python 3.11 或更高版本。当前是 $(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')。CI 只验证了 3.11。"
    exit 1
fi

if [ -d "venv" ]; then
    if [ ! -x "venv/bin/python" ]; then
        echo "错误: venv 目录存在，但没有 venv/bin/python。请删除 venv 后重新运行本脚本。"
        exit 1
    fi
    if ! python_is_311_or_newer venv/bin/python; then
        echo "错误: 现有 venv 不是 Python 3.11 或更高。请删除 venv 后重新运行本脚本，不要复用旧解释器。"
        exit 1
    fi
else
    echo "创建虚拟环境..."
    python3 -m venv venv
    if [ $? -ne 0 ]; then
        echo "错误: 无法创建虚拟环境。"
        exit 1
    fi
fi

echo "激活虚拟环境并安装依赖..."
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "错误: 安装依赖失败。"
    exit 1
fi

echo "运行MR热测量系统..."
python run.py

deactivate
