"""Benchmark 运行器：扫遍 message size 和算法，收集结果。"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any

import torch

from .collectives import CollectiveOp, benchmark_op


@dataclass
class BenchmarkConfig:
    """一次 Benchmark 扫参的配置。"""

    # 待 Benchmark 的操作列表
    ops: list[CollectiveOp] = field(default_factory=lambda: list(CollectiveOp))

    # Message size 扫参范围（字节）
    min_size: int = 1024          # 1 KB
    max_size: int = 256 * 1024 * 1024  # 256 MB
    size_steps: int = 24           # 对数间隔采样点数

    # Benchmark 参数
    num_warmup: int = 5
    num_iters: int = 50
    dtype: torch.dtype = torch.float32

    # 算法扫参（针对 AllReduce）
    algos: list[str] = field(default_factory=lambda: ["Ring", "Tree", "CollnetDirect"])

    # 后端
    backend: str = "nccl"
    world_size: int = 1


@dataclass
class BenchmarkResult:
    """单个集合通信操作在所有 message size 下的结果。"""

    op: str
    backend: str
    world_size: int
    gpu_name: str = ""
    sizes_bytes: list[int] = field(default_factory=list)
    times_ms: list[float] = field(default_factory=list)
    bus_bandwidths_gbps: list[float] = field(default_factory=list)
    algo_results: dict[str, dict] = field(default_factory=dict)


class BenchmarkRunner:
    """编排 Benchmark 扫参并导出结果。"""

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self._gpu_name = ""
        if torch.cuda.is_available():
            self._gpu_name = torch.cuda.get_device_name(0)

        # gloo 使用 CPU 张量通信；NCCL 使用 GPU 张量通信。
        # gloo 使用 CPU 张量可避免 GPU↔CPU 拷贝开销，
        # 避免大尺寸 Benchmark 看起来卡住。
        self.device = torch.device(
            "cuda" if (torch.cuda.is_available() and config.backend == "nccl") else "cpu"
        )

    def _message_sizes(self) -> list[int]:
        """生成对数间隔的 message size 列表。"""
        import numpy as np
        return np.unique(
            np.logspace(
                np.log10(self.config.min_size),
                np.log10(self.config.max_size),
                self.config.size_steps,
            ).astype(np.int64)
        ).tolist()

    def run_op(self, op: CollectiveOp) -> BenchmarkResult:
        """在全部 message size 下对单个集合通信操作进行 Benchmark。"""
        sizes = self._message_sizes()
        result = BenchmarkResult(
            op=op.value,
            backend=self.config.backend,
            world_size=self.config.world_size,
            gpu_name=self._gpu_name,
        )

        print(f"  [{op.value:14s}] sizes={len(sizes)} ", end="", flush=True)
        for i, size in enumerate(sizes):
            t_ms, bw = benchmark_op(
                op=op,
                size_bytes=size,
                world_size=self.config.world_size,
                device=self.device,
                dtype=self.config.dtype,
                num_warmup=self.config.num_warmup,
                num_iters=self.config.num_iters,
            )
            result.sizes_bytes.append(size)
            result.times_ms.append(t_ms)
            result.bus_bandwidths_gbps.append(bw)
            if (i + 1) % 5 == 0:
                print(".", end="", flush=True)

        peak_bw_idx = result.bus_bandwidths_gbps.index(max(result.bus_bandwidths_gbps)) if result.bus_bandwidths_gbps else 0
        print(f" done")
        print(
            f"            min={min(result.times_ms):8.3f}ms  "
            f"max={max(result.times_ms):8.3f}ms  "
            f"peak_bw={result.bus_bandwidths_gbps[peak_bw_idx]:.1f} Gbps  "
            f"(@ {_fmt_size(sizes[peak_bw_idx])})"
        )
        return result

    def run_algo_sweep(self) -> dict[str, BenchmarkResult]:
        """扫遍 NCCL_ALGO 环境变量的值进行 AllReduce 对比。"""
        results = {}
        base_env = os.environ.get("NCCL_ALGO", "")

        for algo in self.config.algos:
            print(f"\n  --- NCCL_ALGO={algo} ---")
            os.environ["NCCL_ALGO"] = algo
            results[algo] = self.run_op(CollectiveOp.ALLREDUCE)

        if base_env:
            os.environ["NCCL_ALGO"] = base_env
        else:
            os.environ.pop("NCCL_ALGO", None)

        return results

    def run_all(self) -> dict[str, Any]:
        """运行所有已配置的 Benchmark 并返回汇总结果。"""
        print(f"\n{'='*60}")
        print(f"  NCCL Benchmark Suite")
        print(f"  Device: {self._gpu_name or 'CPU'}")
        print(f"  Backend: {self.config.backend}")
        print(f"  World size: {self.config.world_size}")
        print(f"{'='*60}")

        all_results: dict[str, Any] = {
            "config": asdict(self.config),
            "gpu_name": self._gpu_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        # 1. 标准操作
        print("\n[1] 不同 message size 下的集合通信操作")
        print("-" * 40)
        for op in self.config.ops:
            result = self.run_op(op)
            all_results[op.value] = asdict(result)

        # 2. 算法扫参（AllReduce）
        if CollectiveOp.ALLREDUCE in self.config.ops and self.config.world_size >= 2:
            print(f"\n[2] AllReduce 算法扫参")
            print("-" * 40)
            algo_results = self.run_algo_sweep()
            all_results["algo_sweep"] = {
                algo: asdict(r) for algo, r in algo_results.items()
            }

        return all_results


def _fmt_size(size_bytes: int) -> str:
    if size_bytes >= 1024 ** 3:
        return f"{size_bytes / 1024**3:.1f} GB"
    elif size_bytes >= 1024 ** 2:
        return f"{size_bytes / 1024**2:.1f} MB"
    elif size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} B"
