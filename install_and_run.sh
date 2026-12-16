#!/bin/bash

echo "MR热测量系统 - 安装和运行脚本"
echo "=============================="

# CI 只验证了 3.11。这里拒绝更低版本，更高版本不假装已经测过。
# 始终调用 venv/bin/python，不 source activate。只剩解释器、
# 却没有独立前缀时，pip 会装进系统 Python，所以还要检查
# sys.prefix != sys.base_prefix。
python_is_311_or_newer() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'
}

venv_python_is_isolated() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.prefix != sys.base_prefix else 1)'
}

if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到 Python。请安装 Python 3.11 或更高版本。CI 只验证了 3.11。"
    exit 1
fi

if ! python_is_311_or_newer python3; then
    echo "错误: 需要 Python 3.11 或更高版本。当前是 $(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')。CI 只验证了 3.11。"
    exit 1
fi

venv_python="venv/bin/python"

if [ -d "venv" ]; then
    if [ ! -x "$venv_python" ]; then
        echo "错误: venv 目录存在，但没有可执行的 venv/bin/python。请删除 venv 后重新运行本脚本。"
        exit 1
    fi
    if ! python_is_311_or_newer "$venv_python"; then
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
    if [ ! -x "$venv_python" ]; then
        echo "错误: 虚拟环境已创建，但没有可执行的 venv/bin/python。请删除 venv 后重新运行本脚本。"
        exit 1
    fi
fi

if ! venv_python_is_isolated "$venv_python"; then
    echo "错误: venv 里的 Python 没有独立前缀（sys.prefix 与 sys.base_prefix 相同）。依赖会装进系统 Python。请删除 venv 后重新运行本脚本。"
    exit 1
fi

echo "用 venv 里的 Python 安装依赖..."
"$venv_python" -m pip install --upgrade pip
if [ $? -ne 0 ]; then
    echo "错误: 升级 pip 失败。请先检查网络和 pip 索引；排除之后若仍然失败，再删除 venv 后重新运行本脚本。"
    exit 1
fi
"$venv_python" -m pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "错误: 安装依赖失败。"
    exit 1
fi

echo "运行MR热测量系统..."
"$venv_python" run.py
if [ $? -ne 0 ]; then
    echo "错误: 应用程序异常退出。"
    exit 1
fi
