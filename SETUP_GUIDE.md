# LMEA 项目设置指南

本指南将帮助您在设备上成功运行 LMEA (Large Language Models as Evolutionary Optimizers) 项目。

## 已修复的问题

✅ 缺失的依赖包（numpy, scipy, networkx）已添加
✅ langchain 版本兼容性问题已修复
✅ pyconcorde 已设置为可选依赖
✅ TSP 问题生成功能正常工作

## 安装步骤

### 方法 1: 使用自动安装脚本

#### Linux/Mac:
```bash
chmod +x setup.sh
./setup.sh
```

#### Windows:
```bash
setup.bat
```

### 方法 2: 手动安装

1. **安装核心依赖**
```bash
pip install -r requirements.txt
```

2. **创建必要的目录**
```bash
mkdir -p data/tsp data/logs data/output
```

3. **（可选）安装 pyconcorde**
```bash
pip install 'pyconcorde @ git+https://github.com/jvkersch/pyconcorde'
```
注意：pyconcorde 安装可能会失败，但这不影响大部分功能的使用。

## 配置 OpenAI API Key

在运行实验之前，需要配置 OpenAI API key：

1. 打开文件 `src/utils.py`
2. 在第 14 行找到 `open_ai_keys` 数组
3. 添加您的 OpenAI API key：

```python
open_ai_keys = ["your-api-key-here"]
```

如果需要运行多线程实验，可以添加多个 key：
```python
open_ai_keys = ["key1", "key2", "key3"]
```

## 运行示例

### 1. 生成 TSP 问题文件

```bash
# 生成随机分布(rue)的 TSP 问题
python src/problem.py -n rue -t rue -d tsp -nc 10,15 -pc 10

# 生成聚类分布(clu)的 TSP 问题
python src/problem.py -n clu -t clu -d tsp -nc 10,15 -pc 10
```

参数说明：
- `-n`: 问题名称前缀
- `-t`: 问题类型 (rue=随机, clu=聚类)
- `-d`: 输出目录
- `-nc`: 节点数量（逗号分隔）
- `-pc`: 每种规模生成的问题数量

### 2. 运行传统算法（不需要 OpenAI API）

```bash
# 测试传统 TSP 算法
python src/experiment.py
```

这将运行以下算法：
- NI (Nearest Insertion)
- RI (Random Insertion)
- FI (Farthest Insertion)
- NN (Nearest Neighbour)
- Christofides Algorithm

### 3. 运行 LLM-based 实验（需要 OpenAI API）

```bash
# 使用基本算法
python src/executor.py -n rue,clu -nc 10,15 -pi 1 -al basic

# 使用进化计算算法
python src/executor.py -n rue,clu -nc 10,15 -pi 1 -al ec
```

参数说明：
- `-n`: 问题名称（逗号分隔）
- `-nc`: 节点数量（逗号分隔）
- `-pi`: 问题实例索引
- `-al`: 算法类型 (basic 或 ec)
- `-ki`: API key 索引（默认 0）

## 查看结果

实验结果将保存在以下位置：

- **TSP 问题文件**: `data/tsp/`
- **日志文件**: `data/logs/`
- **输出结果**: `data/output/`

输出文件包含：
- 每次迭代的距离
- 最优解的 gap (与理论最优解的差距百分比)
- 找到最优解所需的步数
- 完整的路径信息

## 故障排除

### 问题 1: pyconcorde 安装失败

**解决方案**: pyconcorde 是可选的，仅用于计算理论最优解。您可以：
- 忽略此错误，使用传统算法和 LLM 算法
- 如果需要理论最优解，手动安装 Concorde TSP solver

### 问题 2: langchain 导入错误

**解决方案**: 确保安装了正确版本的 langchain：
```bash
pip install --upgrade langchain langchain-openai langchain-community langchain-classic
```

### 问题 3: OpenAI API 错误

**解决方案**: 检查：
- API key 是否正确配置在 `src/utils.py` 中
- API key 是否有效且有足够的额度
- 网络连接是否正常

### 问题 4: CUDA/GPU 相关错误

**解决方案**: 代码默认使用 CPU。如果需要 GPU 支持：
```bash
# 设备参数默认为 "cuda:0"
python src/executor.py -d cpu  # 强制使用 CPU
```

## 项目结构

```
LMEA/
├── data/                  # 数据目录
│   ├── tsp/              # TSP 问题文件
│   ├── logs/             # 日志文件
│   └── output/           # 输出结果
├── src/                   # 源代码
│   ├── data/             # 数据生成模块
│   ├── models/           # 模型实现
│   ├── experiment.py     # 实验主程序
│   ├── executor.py       # 执行器
│   ├── problem.py        # 问题生成器
│   └── utils.py          # 工具函数
├── requirements.txt       # 依赖列表
├── setup.sh              # Linux/Mac 安装脚本
├── setup.bat             # Windows 安装脚本
└── README.md             # 项目说明

```

## 已安装的包

核心包：
- numpy>=1.24.0
- pandas>=2.0.0
- scipy>=1.10.0
- tsplib95>=0.7.1
- pyCombinatorial>=1.1.8
- networkx>=3.0

LLM 相关：
- langchain>=0.1.0
- langchain-openai>=0.0.5
- langchain-community>=0.0.20
- openai>=1.0.0

实验追踪：
- wandb>=0.15.0
- optuna>=3.0.0

## 联系方式

如果遇到问题，请：
1. 检查本指南的故障排除部分
2. 查看 GitHub Issues: https://github.com/cschen1205/LMEA/issues
3. 联系作者: cschen1205@gmail.com

## 论文引用

如果使用本代码，请引用原论文：
```
Large Language Models as Evolutionary Optimizers
https://arxiv.org/abs/2310.19046
```
