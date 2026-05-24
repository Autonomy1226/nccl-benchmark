"""NCCL Benchmark 结果可视化。"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np


def plot_bandwidth_vs_size(
    results: dict[str, Any],
    output_dir: str = "results",
    save: bool = True,
) -> None:
    """绘制每种集合通信操作的总线带宽 vs message size 曲线。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ops_data = {k: v for k, v in results.items()
                if isinstance(v, dict) and "sizes_bytes" in v}

    if not ops_data:
        print("[visualize] 没有可绘制的 Benchmark 数据。")
        return

    colors = {
        "allreduce": "#5B9BD5",
        "allgather": "#ED7D31",
        "alltoall": "#70AD47",
        "reducescatter": "#FFC000",
        "broadcast": "#A855F7",
    }

    fig, ax = plt.subplots(figsize=(12, 6))

    for op_name, data in ops_data.items():
        sizes = np.array(data["sizes_bytes"]) / (1024 ** 2)  # 转换为 MB
        bw = np.array(data["bus_bandwidths_gbps"])
        label = f"{op_name} (峰值={max(bw):.0f} Gbps)" if len(bw) > 0 else op_name
        ax.semilogx(sizes, bw, 'o-', color=colors.get(op_name, "#999"),
                    label=label, markersize=4, linewidth=1.5)

    # 标注理论 PCIe 带宽
    pcie_bw = _pcie_theoretical_bw()
    if pcie_bw > 0:
        ax.axhline(y=pcie_bw, color="red", linestyle="--", alpha=0.4,
                   label=f"PCIe 理论带宽 ({pcie_bw:.0f} Gbps)")

    ax.set_xlabel("消息大小 (MB)", fontsize=11)
    ax.set_ylabel("总线带宽 (Gbps)", fontsize=11)
    ax.set_title("NCCL 集合操作：总线带宽 vs 消息大小", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    if save:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "bandwidth_vs_size.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[visualize] 已保存 → {path}")
    plt.close(fig)


def plot_algo_comparison(
    algo_sweep: dict[str, Any],
    output_dir: str = "results",
    save: bool = True,
) -> None:
    """对比不同 NCCL_ALGO 值下 AllReduce 的性能。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = {"Ring": "#5B9BD5", "Tree": "#ED7D31", "CollnetDirect": "#70AD47"}

    for algo, data in algo_sweep.items():
        if not isinstance(data, dict) or "sizes_bytes" not in data:
            continue
        sizes = np.array(data["sizes_bytes"]) / (1024 ** 2)
        bw = np.array(data["bus_bandwidths_gbps"])
        ax.semilogx(sizes, bw, 'o-', color=colors.get(algo, "#999"),
                    label=f"NCCL_ALGO={algo}", markersize=4, linewidth=1.5)

    ax.set_xlabel("消息大小 (MB)", fontsize=11)
    ax.set_ylabel("总线带宽 (Gbps)", fontsize=11)
    ax.set_title("AllReduce：NCCL_ALGO 对比", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    if save:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "algo_comparison.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[visualize] 已保存 → {path}")
    plt.close(fig)


def plot_topology(
    topology_graph: Any,
    output_dir: str = "results",
    save: bool = True,
) -> None:
    """将 GPU 拓扑图渲染为文本图并导出 JSON。"""
    gpus = topology_graph.gpus
    links = topology_graph.links

    lines = []
    lines.append("=" * 50)
    lines.append("  GPU 拓扑")
    lines.append("=" * 50)

    for g in gpus:
        lines.append(f"  GPU {g.index}: {g.name}  ({g.memory_gb:.1f} GB)  [{g.pci_bus_id}]")

    if topology_graph.nvlink_enabled:
        lines.append(f"\n  NVLink: 已启用 ({sum(1 for l in links if l.link_type == 'NVLink')} 条链路)")
    else:
        lines.append("\n  NVLink: 未检测到（单 GPU 或无 NVLink）")

    lines.append("\n  链路:")
    for l in links:
        lines.append(f"    {l.src} ←→ {l.dst}  [{l.link_type}]  {l.bandwidth_gbps:.1f} Gbps")

    # 根据 GPU 型号推断 PCIe 带宽
    pcie_bw = _pcie_theoretical_bw()
    theoretical = (pcie_bw / 8) if pcie_bw > 0 else 0
    lines.append(f"\n  估算 PCIe: GEN4x16 → {theoretical:.1f} GB/s ({pcie_bw:.0f} Gbps)")

    print("\n".join(lines))

    if save:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "topology.json")
        import json as _json
        with open(path, "w") as f:
            _json.dump({
                "gpus": [{"index": g.index, "name": g.name, "pci_bus_id": g.pci_bus_id, "memory_gb": g.memory_gb} for g in gpus],
                "links": [{"src": l.src, "dst": l.dst, "type": l.link_type, "bw_gbps": l.bandwidth_gbps} for l in links],
                "nvlink_enabled": topology_graph.nvlink_enabled,
                "estimated_pcie_gbps": pcie_bw,
            }, f, indent=2)
        print(f"[visualize] 拓扑已保存 → {path}")


def _pcie_theoretical_bw() -> float:
    """根据 GPU 代际估算 PCIe 带宽。"""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            # Blackwell (RTX 50xx) → PCIe 5.0 x16 → ~504 Gbps
            # Ada (RTX 40xx) → PCIe 4.0 x16 → ~252 Gbps
            # Ampere (RTX 30xx) → PCIe 4.0 x16 → ~252 Gbps
            if any(x in name for x in ["RTX 50", "RTX 5060"]):
                return 504.0
            elif any(x in name for x in ["RTX 40", "RTX 30"]):
                return 252.0
    except Exception:
        pass
    return 252.0  # 默认：PCIe 4.0 x16
