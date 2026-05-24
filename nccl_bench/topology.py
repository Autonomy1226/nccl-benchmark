"""GPU 拓扑发现与 NCCL 拓扑 XML 解析。

单 GPU 系统提取 PCIe 层级；多 GPU / NVLink 系统揭示
NCCL 使用的完整 GPU 间互联图。
"""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GpuInfo:
    """单张 GPU 的关键信息。"""

    index: int
    name: str
    pci_bus_id: str
    memory_gb: float
    compute_capability: str = ""


@dataclass
class TopologyLink:
    """两张 GPU 之间或 GPU 与 NIC/CPU 节点之间的链路。"""

    src: str
    dst: str
    link_type: str  # "NVLink"、"PCIe"、"SYS"（NUMA）、"NIC"
    bandwidth_gbps: float = 0.0


@dataclass
class TopologyGraph:
    """解析后的 GPU 拓扑图。"""

    gpus: list[GpuInfo] = field(default_factory=list)
    links: list[TopologyLink] = field(default_factory=list)
    nvlink_enabled: bool = False
    raw_xml: str = ""

    @property
    def num_gpus(self) -> int:
        return len(self.gpus)


# ---------------------------------------------------------------------------
# GPU 发现（始终可用，不依赖 NCCL）
# ---------------------------------------------------------------------------

def get_gpu_topology() -> list[GpuInfo]:
    """通过 PyTorch CUDA 运行时发现 GPU。"""
    gpus = []
    try:
        import torch
    except ImportError:
        return gpus

    if not torch.cuda.is_available():
        return gpus

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gpus.append(GpuInfo(
            index=i,
            name=props.name,
            pci_bus_id=f"{props.pci_bus_id:04x}" if hasattr(props, "pci_bus_id") else "N/A",
            memory_gb=props.total_memory / (1024 ** 3),
            compute_capability=f"{props.major}.{props.minor}",
        ))
    return gpus


# ---------------------------------------------------------------------------
# NCCL 拓扑 XML（需要 NCCL 运行时或 nccl-tools）
# ---------------------------------------------------------------------------

def get_nccl_topology_text() -> str | None:
    """尝试通过 PyTorch 获取 NCCL 拓扑 XML。

    NCCL 通过环境变量和内部 API 暴露拓扑信息。
    本文通过 NCCL_TOPO_DUMP_FILE 机制尝试读取。
    """
    import os
    import tempfile

    try:
        import torch

        if not torch.cuda.is_available():
            return None

        # 通过设置 NCCL_TOPO_DUMP_FILE 触发 NCCL 拓扑生成
        tmpfile = os.path.join(tempfile.gettempdir(), "nccl_topo_dump.xml")
        os.environ["NCCL_TOPO_DUMP_FILE"] = tmpfile

        try:
            import torch.distributed as dist

            if not dist.is_initialized():
                return _build_fallback_topology()
        except Exception:
            pass

        if os.path.exists(tmpfile):
            with open(tmpfile, "r", encoding="utf-8") as f:
                return f.read()
    except Exception:
        pass

    return _build_fallback_topology()


def _build_fallback_topology() -> str | None:
    """根据 CUDA 设备属性构建最小拓扑 XML。"""
    gpus = get_gpu_topology()
    if not gpus:
        return None

    lines = ['<?xml version="1.0"?>', '<system version="1">']
    for g in gpus:
        lines.append(
            f'  <gpu dev="{g.index}" rank="{g.index}" busid="{g.pci_bus_id}" '
            f'name="{g.name}" sm="{g.compute_capability}" mem="{g.memory_gb:.1f}GiB"/>'
        )
    # 假设所有 GPU 通过 PCIe 连接到 CPU（常见的单 GPU 拓扑）
    lines.append('  <cpu numaid="0" aff="0"/>')
    for g in gpus:
        lines.append(f'  <pcie gpu="{g.index}" cpu="0" link="GEN4x16" speed="32.0 GB/s"/>')
    lines.append('</system>')
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# XML 解析
# ---------------------------------------------------------------------------

def parse_topology_xml(xml_text: str) -> TopologyGraph:
    """将 NCCL 拓扑 XML 解析为结构化图。"""
    graph = TopologyGraph(raw_xml=xml_text)

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return graph

    # 解析 GPU 节点
    for elem in root.findall("gpu"):
        graph.gpus.append(GpuInfo(
            index=int(elem.get("dev", 0)),
            name=elem.get("name", "Unknown"),
            pci_bus_id=elem.get("busid", "N/A"),
            memory_gb=float(elem.get("mem", "0").replace("GiB", "")),
            compute_capability=elem.get("sm", ""),
        ))

    # 解析 NVLink 连接
    for elem in root.findall("nvlink"):
        src = f"gpu{elem.get('dev', '0')}"
        dst = f"gpu{elem.get('target', '0')}"
        bw_str = elem.get("bw", "0")
        bw = _parse_bw(bw_str)
        graph.links.append(TopologyLink(src=src, dst=dst, link_type="NVLink", bandwidth_gbps=bw))
        graph.nvlink_enabled = True

    # 解析 PCIe 连接
    for elem in root.findall("pcie"):
        src = f"gpu{elem.get('gpu', '0')}" if elem.get("gpu") is not None else "cpu0"
        dst = f"cpu{elem.get('cpu', '0')}" if elem.get("cpu") is not None else "cpu0"
        speed = elem.get("speed", "")
        bw = _pcie_bw_gbps(speed)
        graph.links.append(TopologyLink(src=src, dst=dst, link_type="PCIe", bandwidth_gbps=bw))

    return graph


def _parse_bw(bw_str: str) -> float:
    """解析带宽字符串（如 '50.0 GB/s'）→ Gbps 浮点数。"""
    try:
        parts = bw_str.strip().split()
        if len(parts) >= 2:
            value = float(parts[0])
            unit = parts[1].upper()
            if "GB/S" in unit:
                return value * 8  # GB/s → Gbps
            return value
        return float(bw_str)
    except (ValueError, IndexError):
        return 0.0


def _pcie_bw_gbps(speed: str) -> float:
    """将 PCIe 速度标签转换为 Gbps。

    GEN4x16 ≈ 256 Gbps（32 GB/s），GEN3x16 ≈ 128 Gbps（16 GB/s），以此类推。
    """
    if not speed:
        return 0.0
    speed = speed.upper().replace(" ", "")
    try:
        if "GEN" in speed and "X" in speed:
            gen_part = speed.split("GEN")[1].split("X")[0]
            width_part = speed.split("X")[1]
            gen = int(gen_part)
            width = int(width_part)
            # PCIe 每通道带宽：GEN1=2.5、GEN2=5、GEN3=8、GEN4=16、GEN5=32 GT/s
            # 有效值：约每通道 985 MB/s
            per_lane_gbps = {1: 2.5, 2: 5.0, 3: 8.0, 4: 16.0, 5: 32.0}
            gt_per_lane = per_lane_gbps.get(gen, 16.0)
            # 128b/130b 编码 → 效率约 0.985
            return gt_per_lane * width * 0.985
    except (ValueError, IndexError):
        pass
    return 0.0
