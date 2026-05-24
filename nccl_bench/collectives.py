"""通过 torch.distributed 进行集合通信操作的性能基准测试。

在多种 message size 下测量 AllReduce、AllGather、All-to-All、
ReduceScatter 和 Broadcast 的延迟与总线带宽。

总线带宽公式参考（NCCL 约定）：
  AllReduce:      bw = 2 * (n-1)/n * S / t      （Ring 算法）
  AllGather:      bw = (n-1)/n * S / t
  ReduceScatter:  bw = (n-1)/n * S / t
  All-to-All:     bw = (n-1)/n * S / t           （等尺寸全交换）
  Broadcast:      bw = S / t                     （一对多）
  其中 n = world_size，S = message size（字节），t = 时间（秒）
"""

from __future__ import annotations

import enum
import time
from typing import Callable

import torch
import torch.distributed as dist


class CollectiveOp(str, enum.Enum):
    ALLREDUCE = "allreduce"
    ALLGATHER = "allgather"
    ALLTOALL = "alltoall"
    REDUCESCATTER = "reducescatter"
    BROADCAST = "broadcast"


# ---------------------------------------------------------------------------
# 每种操作的 Benchmark
# ---------------------------------------------------------------------------

def benchmark_allreduce(
    tensor: torch.Tensor,
    world_size: int,
    num_warmup: int = 5,
    num_iters: int = 50,
    algo: str | None = None,
) -> tuple[float, float]:
    """Benchmark all_reduce。返回 (平均耗时ms, 总线带宽Gbps)。"""
    size_bytes = tensor.numel() * tensor.element_size()
    # 预热
    for _ in range(num_warmup):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    _sync(tensor.device)

    start = time.perf_counter()
    for _ in range(num_iters):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    _sync(tensor.device)
    elapsed_s = (time.perf_counter() - start) / num_iters

    avg_time_ms = elapsed_s * 1000.0
    n = world_size
    if n > 1:
        bus_bw = (2.0 * (n - 1) / n) * size_bytes / elapsed_s
    else:
        bus_bw = 2.0 * size_bytes / elapsed_s  # 单 GPU：测量本地峰值带宽
    return avg_time_ms, bus_bw / 1e9


def benchmark_allgather(
    tensor: torch.Tensor,
    world_size: int,
    num_warmup: int = 5,
    num_iters: int = 50,
) -> tuple[float, float]:
    """Benchmark all_gather。返回 (平均耗时ms, 总线带宽Gbps)。"""
    size_bytes = tensor.numel() * tensor.element_size()
    output_list = [torch.zeros_like(tensor) for _ in range(world_size)]

    for _ in range(num_warmup):
        dist.all_gather(output_list, tensor)
    _sync(tensor.device)

    start = time.perf_counter()
    for _ in range(num_iters):
        dist.all_gather(output_list, tensor)
    _sync(tensor.device)
    elapsed_s = (time.perf_counter() - start) / num_iters

    avg_time_ms = elapsed_s * 1000.0
    n = world_size
    if n > 1:
        bus_bw = ((n - 1) / n) * size_bytes / elapsed_s
    else:
        bus_bw = size_bytes / elapsed_s
    return avg_time_ms, bus_bw / 1e9


def benchmark_reducescatter(
    tensor: torch.Tensor,
    world_size: int,
    num_warmup: int = 5,
    num_iters: int = 50,
) -> tuple[float, float]:
    """Benchmark reduce_scatter。返回 (平均耗时ms, 总线带宽Gbps)。"""
    size_bytes = tensor.numel() * tensor.element_size() // world_size
    output = torch.zeros(
        tensor.shape[0] // world_size, *tensor.shape[1:],
        dtype=tensor.dtype, device=tensor.device,
    )
    input_list = list(tensor.chunk(world_size))

    for _ in range(num_warmup):
        dist.reduce_scatter(output, input_list, op=dist.ReduceOp.SUM)
    _sync(tensor.device)

    start = time.perf_counter()
    for _ in range(num_iters):
        dist.reduce_scatter(output, input_list, op=dist.ReduceOp.SUM)
    _sync(tensor.device)
    elapsed_s = (time.perf_counter() - start) / num_iters

    avg_time_ms = elapsed_s * 1000.0
    n = world_size
    if n > 1:
        bus_bw = ((n - 1) / n) * size_bytes / elapsed_s
    else:
        bus_bw = size_bytes / elapsed_s
    return avg_time_ms, bus_bw / 1e9


def benchmark_alltoall(
    tensor: torch.Tensor,
    world_size: int,
    num_warmup: int = 5,
    num_iters: int = 50,
) -> tuple[float, float]:
    """Benchmark all_to_all。返回 (平均耗时ms, 总线带宽Gbps)。"""
    size_bytes = tensor.numel() * tensor.element_size()
    output = torch.zeros_like(tensor)
    send_list = list(tensor.chunk(world_size))
    recv_list = list(output.chunk(world_size))

    for _ in range(num_warmup):
        dist.all_to_all(recv_list, send_list)
    _sync(tensor.device)

    start = time.perf_counter()
    for _ in range(num_iters):
        dist.all_to_all(recv_list, send_list)
    _sync(tensor.device)
    elapsed_s = (time.perf_counter() - start) / num_iters

    avg_time_ms = elapsed_s * 1000.0
    n = world_size
    if n > 1:
        bus_bw = ((n - 1) / n) * size_bytes / elapsed_s
    else:
        bus_bw = size_bytes / elapsed_s
    return avg_time_ms, bus_bw / 1e9


def benchmark_broadcast(
    tensor: torch.Tensor,
    world_size: int,
    src_rank: int = 0,
    num_warmup: int = 5,
    num_iters: int = 50,
) -> tuple[float, float]:
    """Benchmark broadcast。返回 (平均耗时ms, 总线带宽Gbps)。"""
    size_bytes = tensor.numel() * tensor.element_size()

    for _ in range(num_warmup):
        dist.broadcast(tensor, src=src_rank)
    _sync(tensor.device)

    start = time.perf_counter()
    for _ in range(num_iters):
        dist.broadcast(tensor, src=src_rank)
    _sync(tensor.device)
    elapsed_s = (time.perf_counter() - start) / num_iters

    avg_time_ms = elapsed_s * 1000.0
    bus_bw = size_bytes / elapsed_s / 1e9
    return avg_time_ms, bus_bw


# ---------------------------------------------------------------------------
# 统一接口
# ---------------------------------------------------------------------------

BENCH_FUNCS: dict[CollectiveOp, Callable] = {
    CollectiveOp.ALLREDUCE: benchmark_allreduce,
    CollectiveOp.ALLGATHER: benchmark_allgather,
    CollectiveOp.ALLTOALL: benchmark_alltoall,
    CollectiveOp.REDUCESCATTER: benchmark_reducescatter,
    CollectiveOp.BROADCAST: benchmark_broadcast,
}


def benchmark_op(
    op: CollectiveOp,
    size_bytes: int,
    world_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    num_warmup: int = 5,
    num_iters: int = 50,
    algo: str | None = None,
) -> tuple[float, float]:
    """在给定 message size 下对单个集合通信操作进行 Benchmark。

    返回 (平均耗时ms, 总线带宽Gbps)。
    """
    n_elements = max(1, size_bytes // dtype.itemsize)

    if op == CollectiveOp.BROADCAST:
        tensor = torch.randn(n_elements, dtype=dtype, device=device)
    elif op == CollectiveOp.REDUCESCATTER:
        n_elements = ((n_elements + world_size - 1) // world_size) * world_size
        tensor = torch.randn(n_elements, dtype=dtype, device=device)
    elif op == CollectiveOp.ALLTOALL:
        n_elements = ((n_elements + world_size - 1) // world_size) * world_size
        tensor = torch.randn(n_elements, dtype=dtype, device=device)
    elif op == CollectiveOp.ALLGATHER:
        tensor = torch.randn(n_elements, dtype=dtype, device=device)
    else:  # allreduce
        tensor = torch.randn(n_elements, dtype=dtype, device=device)

    func = BENCH_FUNCS[op]

    # 设置 NCCL 算法（如指定）
    if algo is not None and op == CollectiveOp.ALLREDUCE:
        import os
        os.environ["NCCL_ALGO"] = algo

    # Broadcast 的函数签名与其他 op 不同（多了 src_rank 参数）
    if op == CollectiveOp.BROADCAST:
        return func(tensor, world_size, num_warmup=num_warmup, num_iters=num_iters)

    return func(tensor, world_size, num_warmup, num_iters)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
