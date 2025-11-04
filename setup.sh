#!/bin/bash

# LMEA 项目安装脚本
# 用于设置运行环境并安装所有必需的依赖

set -e  # 遇到错误时退出

echo "================================"
echo "LMEA 项目环境设置"
echo "================================"
echo ""

# 检查 Python 版本
echo "检查 Python 版本..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "当前 Python 版本: $python_version"
echo ""

# 升级 pip
echo "升级 pip..."
python3 -m pip install --upgrade pip
echo ""

# 安装 pyconcorde (需要特殊处理)
echo "安装 pyconcorde..."
echo "注意: pyconcorde 需要从 GitHub 安装"
pip install 'pyconcorde @ git+https://github.com/jvkersch/pyconcorde' || {
    echo "警告: pyconcorde 安装失败。这可能需要系统依赖（如 concorde solver）"
    echo "您可以稍后手动安装: pip install 'pyconcorde @ git+https://github.com/jvkersch/pyconcorde'"
}
echo ""

# 安装其他依赖
echo "安装项目依赖..."
pip install -r requirements.txt
echo ""

# 创建必要的目录
echo "创建必要的目录结构..."
mkdir -p data/tsp
mkdir -p data/logs
mkdir -p data/output
echo ""

echo "================================"
echo "安装完成!"
echo "================================"
echo ""
echo "下一步:"
echo "1. 在 src/utils.py 文件的第14行配置您的 OpenAI API key"
echo "2. 运行: python src/problem.py -name tsp -t rue -d tsp -nc 10,15 -pc 10"
echo "   来生成测试问题"
echo "3. 运行: python src/executor.py -n rue,clu -nc 10,15 -pi 1 -al ec"
echo "   来执行实验"
echo ""
