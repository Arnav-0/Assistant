"""System monitoring: CPU, RAM, disk, battery, running processes."""

from __future__ import annotations

import platform
import shutil
import time

from src.assistant.tools.registry import ToolRegistry


def register(registry: ToolRegistry) -> None:
    """Register system monitoring tools."""

    @registry.tool(
        name="get_system_status",
        description="Get system resource status: CPU usage, RAM, disk space, battery, and uptime.",
    )
    async def get_system_status() -> str:
        try:
            import psutil
        except ImportError:
            return _fallback_system_status()

        cpu = psutil.cpu_percent(interval=1)
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage("/")
        uptime_h = (time.time() - psutil.boot_time()) / 3600

        lines = [
            f"CPU: {cpu}%",
            f"RAM: {mem.used / (1024**3):.1f}/{mem.total / (1024**3):.1f} GB ({mem.percent}%)",
            f"Disk: {disk.used / (1024**3):.0f}/{disk.total / (1024**3):.0f} GB ({disk.percent}% used, {disk.free / (1024**3):.0f} GB free)",
            f"Uptime: {uptime_h:.1f} hours",
        ]

        battery = psutil.sensors_battery()
        if battery:
            status = "charging" if battery.power_plugged else "on battery"
            remaining = f", {battery.secsleft // 60}min remaining" if battery.secsleft > 0 else ""
            lines.append(f"Battery: {battery.percent}% ({status}{remaining})")

        return "\n".join(lines)

    @registry.tool(
        name="get_top_processes",
        description="List the top processes by CPU or memory usage.",
    )
    async def get_top_processes() -> str:
        try:
            import psutil
        except ImportError:
            return "psutil not installed. Install with: uv add psutil"

        procs = []
        for proc in psutil.process_iter(["name", "cpu_percent", "memory_percent"]):
            try:
                info = proc.info
                if info["cpu_percent"] > 0.5 or info["memory_percent"] > 0.5:
                    procs.append(info)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        procs.sort(key=lambda x: x["cpu_percent"], reverse=True)
        top = procs[:15]

        if not top:
            return "No significant processes running."

        lines = ["Top processes:"]
        for p in top:
            lines.append(
                f"  {p['name']}: CPU {p['cpu_percent']:.1f}%, MEM {p['memory_percent']:.1f}%"
            )
        return "\n".join(lines)


def _fallback_system_status() -> str:
    """Fallback when psutil not installed."""
    disk = shutil.disk_usage("/")
    return (
        f"OS: {platform.system()} {platform.release()}\n"
        f"Disk: {disk.used / (1024**3):.0f}/{disk.total / (1024**3):.0f} GB "
        f"({disk.free / (1024**3):.0f} GB free)\n"
        f"Note: Install psutil for detailed CPU/RAM/battery info: uv add psutil"
    )
