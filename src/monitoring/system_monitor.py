from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone

import psutil

system_log = logging.getLogger("system_monitoring")


def _gpu_info() -> dict | None:
    """Загрузка и температура NVIDIA GPU через nvidia-smi. Если видеокарты или утилиты нет, None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2).stdout.strip().splitlines()[0]
        util, used, total, temp = [float(x) for x in out.split(",")]
        return {"util_percent": util, "mem_used_mb": used, "mem_total_mb": total, "temp_c": temp}
    except Exception:
        return None


def _cpu_temp() -> float | None:
    """psutil умеет температуру только на Linux; на Windows возвращает None (датчика нет в API)."""
    try:
        temps = psutil.sensors_temperatures()
        for entries in temps.values():
            if entries:
                return float(entries[0].current)
    except Exception:
        pass
    return None


class SystemMonitor:
    """Раз в секунду пишет status.json (для API), раз в interval_sec строку в журнал
    system_monitoring.log: CPU, RAM, диск, температура, FPS"""

    def __init__(self, status_file: str = "status.json", interval_sec: float = 10.0, disk_path: str = "."):
        self.status_file = status_file
        self.interval = interval_sec
        self.disk_path = disk_path
        self._started = time.time()
        self._last_status = 0.0
        self._last_log = 0.0
        psutil.cpu_percent(None)

    def update(self, fps: float, camera: str, events_total: int) -> None:
        now = time.time()
        if now - self._last_status < 1.0:
            return
        self._last_status = now
        status = {
            "camera": camera,                        # connected | lost
            "fps": round(fps, 1),
            "model": "loaded",
            "cpu_percent": psutil.cpu_percent(None),
            "ram_percent": psutil.virtual_memory().percent,
            "disk_free_gb": round(shutil.disk_usage(self.disk_path).free / 1e9, 1),
            "uptime_sec": int(now - self._started),
            "events_total": events_total,
            "updated": datetime.now(timezone.utc).isoformat(),
        }
        self._write(status)
        if now - self._last_log >= self.interval:
            self._last_log = now
            gpu, temp = _gpu_info(), _cpu_temp()
            system_log.info("camera=%s fps=%.1f cpu=%.0f%% ram=%.0f%% disk_free=%.1fGB cpu_temp=%s gpu=%s",
                            camera, fps, status["cpu_percent"], status["ram_percent"],
                            status["disk_free_gb"], f"{temp:.0f}C" if temp is not None else "n/a",
                            json.dumps(gpu) if gpu else "n/a")

    def _write(self, status: dict) -> None:
        """Атомарная запись: читающий API никогда не увидит наполовину записанный файл."""
        tmp = self.status_file + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(status, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.status_file)
        except OSError as e:
            system_log.error("Cannot write %s: %s", self.status_file, e)