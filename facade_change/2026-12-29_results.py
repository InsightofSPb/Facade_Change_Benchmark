"""Large benchmark outputs are separate from immutable WSL inputs and shared weights."""
from __future__ import annotations

import os
import platform
import shutil
import tempfile
from pathlib import Path

from .io import read_json, write_json

DRIVE = Path("/mnt/d")


def full_root(source):
    """Route only the standard WSL dataset. Custom roots and small fixtures stay self-contained."""
    default = Path.home() / "Facade_Change_Benchmark/pipeline_full"
    if source != default.resolve() or "microsoft" not in platform.release().lower():
        return source
    if not DRIVE.is_mount():
        raise ValueError(f"Диск D не подключён в {DRIVE}. Запись результатов на C отключена.")
    target = DRIVE / "FacadeResults/pipeline_full"
    if target.resolve() != target:
        raise ValueError(f"Путь к результатам перенаправлен · {target}")
    return target


def check_output(path, *, probe=False):
    """Audit is read-only. Check the actual write/rename protocol before a long run."""
    volume = next(p for p in (path, *path.parents) if p.exists())
    if not volume.is_dir() or not os.access(volume, os.W_OK):
        raise ValueError(f"Нет доступа на запись · {volume}")
    free = shutil.disk_usage(volume).free / 2**30
    print(f"Результаты · {path} · свободно {free:.1f} ГиБ · {volume}", flush=True)
    if probe:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path) as temp:
            file = Path(temp) / "2026-12-29-write.json"
            write_json(file, {"ok": False})
            write_json(file, {"ok": True})
            if read_json(file) != {"ok": True}:
                raise ValueError(f"Ошибка проверки записи · {path}")
    return free
