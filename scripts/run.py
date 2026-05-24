#!/usr/bin/env python3
"""NCCL 集合通信 Benchmark — 主入口。

用法：
    # 完整 Benchmark 套件（全部操作、全部 message size）
    python scripts/run.py

    # 仅指定操作
    python scripts/run.py --ops allreduce,allgather

    # 多 GPU（N 个进程 = N 张 GPU）
    python scripts/run.py --world-size 2

    # 快速测试（小范围、少迭代）
    python scripts/run.py --quick

    # 仅拓扑分析
    python scripts/run.py --topology-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from nccl_bench.collectives import CollectiveOp
from nccl_bench.runner import BenchmarkRunner, BenchmarkConfig
from nccl_bench.topology import (
    get_gpu_topology,
    get_nccl_topology_text,
    parse_topology_xml,
)
from nccl_bench.visualize import (
    plot_bandwidth_vs_size,
    plot_topology,
)


def main():
    parser = argparse.ArgumentParser(
        description="NCCL 集合通信 Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--ops", type=str, default="all",
                        help="逗号分隔的操作列表: allreduce,allgather,alltoall,reducescatter,broadcast（默认: all）")
    parser.add_argument("--min-size", type=str, default="1KB",
                        help="最小消息大小（默认: 1KB）")
    parser.add_argument("--max-size", type=str, default="256MB",
                        help="最大消息大小（默认: 256MB）")
    parser.add_argument("--size-steps", type=int, default=20,
                        help="对数间隔采样点数（默认: 20）")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--world-size", type=int, default=1,
                        help="GPU/进程数（默认: 1）")
    parser.add_argument("--backend", type=str, default="nccl",
                        choices=["nccl", "gloo"])
    parser.add_argument("--output", type=str, default="results")
    parser.add_argument("--quick", action="store_true",
                        help="快速模式：小范围、少迭代")
    parser.add_argument("--topology-only", action="store_true",
                        help="仅分析拓扑，不运行 Benchmark")

    args = parser.parse_args()

    # --- 检查环境 ---
    if not torch.cuda.is_available():
        print("CUDA 不可用，降级到 CPU（gloo 后端）。")
        args.backend = "gloo"

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    actual_world = min(args.world_size, gpu_count) if gpu_count > 0 else args.world_size

    print(f"设备:   {torch.cuda.get_device_name(0) if gpu_count > 0 else 'CPU'}")
    print(f"GPU:    {gpu_count} 个可用，使用 world_size={actual_world}")
    print(f"后端:   {args.backend}")

    # --- 解析 size ---
    min_size = _parse_size(args.min_size)
    max_size = _parse_size(args.max_size)

    if args.quick:
        min_size = 1024
        max_size = 16 * 1024 * 1024  # 16 MB
        args.size_steps = 12
        args.iterations = 20

    # --- 拓扑分析 ---
    print(f"\n{'='*60}")
    print("  GPU 拓扑分析")
    print(f"{'='*60}")

    gpus = get_gpu_topology()
    for g in gpus:
        print(f"  GPU {g.index}: {g.name}  |  {g.memory_gb:.1f} GB  |  PCI: {g.pci_bus_id}  |  SM {g.compute_capability}")

    xml_text = get_nccl_topology_text()
    if xml_text:
        topo_graph = parse_topology_xml(xml_text)
        plot_topology(topo_graph, output_dir=args.output)

    if args.topology_only:
        return

    # --- 解析操作列表 ---
    if args.ops.lower() == "all":
        ops = list(CollectiveOp)
    else:
        ops = [CollectiveOp(o.strip().lower()) for o in args.ops.split(",")]

    # --- 运行 Benchmark ---
    config = BenchmarkConfig(
        ops=ops,
        min_size=min_size,
        max_size=max_size,
        size_steps=args.size_steps,
        num_warmup=args.warmup,
        num_iters=args.iterations,
        backend=args.backend,
        world_size=actual_world,
    )

    # 初始化分布式环境
    # 先尝试 NCCL，失败时降级到 gloo（Windows 版 PyTorch 通常不带 NCCL）。
    import torch.distributed as dist
    init_file = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", ".rendezvous_bench")
    )
    init_uri = f"file:///{init_file.replace(os.sep, '/')}"

    backend = args.backend
    try:
        dist.init_process_group(
            backend=backend,
            rank=0,
            world_size=actual_world,
            init_method=init_uri,
        )
    except Exception as e:
        print(f"  {backend} 初始化失败（{e}），降级到 gloo")
        backend = "gloo"
        config.backend = backend
        dist.init_process_group(
            backend=backend,
            rank=0,
            world_size=actual_world,
            init_method=init_uri,
        )

    # 退出时清理 rendezvous 文件
    import atexit
    def _cleanup():
        dist.destroy_process_group()
        try:
            os.remove(init_file)
        except OSError:
            pass
    atexit.register(_cleanup)

    runner = BenchmarkRunner(config)
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    all_results = runner.run_all()

    # --- 保存结果 ---
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(output_dir, f"nccl_bench_{timestamp}.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[✓] 结果已保存 → {result_path}")

    # 同时保存为 latest
    latest_path = os.path.join(output_dir, "results_latest.json")
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # --- 可视化 ---
    plot_bandwidth_vs_size(all_results, output_dir=output_dir)

    # 算法对比图（如有）
    if "algo_sweep" in all_results:
        from nccl_bench.visualize import plot_algo_comparison
        plot_algo_comparison(all_results["algo_sweep"], output_dir=output_dir)

    print("\n完成。")


def _parse_size(s: str) -> int:
    s = s.strip().upper().replace("B", "")
    multipliers = {"K": 1024, "M": 1024**2, "G": 1024**3}
    for suffix, mult in multipliers.items():
        if s.endswith(suffix):
            return int(float(s[:-1]) * mult)
    return int(s)


if __name__ == "__main__":
    main()
