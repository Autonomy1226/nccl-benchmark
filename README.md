# NCCL Collective Communication Benchmark

基于 PyTorch + NCCL 的 GPU 集合通信性能基准测试与拓扑分析工具。

## 测什么

对 5 种集合通信操作（AllReduce / AllGather / All-to-All / ReduceScatter / Broadcast）在不同 message size 下测量 **bus bandwidth**（总线带宽），同时分析 GPU 拓扑结构（PCIe / NVLink / NUMA 层级）。

## 为什么做

NCCL 是大模型分布式训练/推理的通信基础设施。AllReduce 用于 DDP 梯度同步，All-to-All 用于 MoE Token Dispatch，ReduceScatter 用于 FSDP/TP。本项目量化这些操作的**实际性能上限**，对比不同 NCCL 算法的性能差异。

## 项目结构

```
nccl-benchmark/
├── nccl_bench/
│   ├── collectives.py      # 5 种集合通信的 benchmark 实现
│   ├── runner.py           # 扫参编排（size sweep + algo sweep）
│   ├── topology.py         # GPU 拓扑 XML 解析
│   └── visualize.py        # 带宽曲线 + 拓扑可视化
├── scripts/
│   └── run.py              # CLI 入口
└── results/                # 输出目录
```

## 快速开始

```bash
pip install -r requirements.txt
python scripts/run.py
```

## 使用示例

```bash
# 全部 5 种 op + 全量 size sweep
python scripts/run.py

# 只看 AllReduce 和 All-to-All
python scripts/run.py --ops allreduce,alltoall

# 快速模式（小范围，少迭代）
python scripts/run.py --quick

# 仅分析 GPU 拓扑
python scripts/run.py --topology-only
```

## 关键参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--ops` | 待测操作（逗号分隔） | 全部 |
| `--min-size` | 最小消息大小 | 1KB |
| `--max-size` | 最大消息大小 | 256MB |
| `--size-steps` | 对数采点数量 | 20 |
| `--world-size` | GPU 数量 | 1 |
| `--backend` | nccl / gloo | nccl |

## Bus Bandwidth 公式

```
AllReduce     : BW = 2 * (n-1)/n * S / t
AllGather     : BW = (n-1)/n * S / t
ReduceScatter : BW = (n-1)/n * S / t
All-to-All    : BW = (n-1)/n * S / t
Broadcast     : BW = S / t
```

其中 n = GPU 数量，S = message size (bytes)，t = 时间 (seconds)。

## 输出示例

```
results/
├── bandwidth_vs_size.png    # 5 条 BW-vs-Size 曲线
├── algo_comparison.png      # AllReduce Ring/Tree/Collnet 对比
├── topology.json            # GPU 拓扑结构
└── nccl_bench_*.json        # 原始数据
```

## RTX 5060 单卡说明

单卡时 NCCL 操作在设备内完成（无跨 GPU 通信），测到的是 **GPU 内带宽**（intra-GPU bandwidth）。多卡时的跨 GPU 带宽取决于 NVLink 或 PCIe 瓶颈。代码已预留 world_size > 1 的多卡路径。


