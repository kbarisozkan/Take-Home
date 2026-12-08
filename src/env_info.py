"""Write a compact hardware/software summary to results/environment.txt.

Usage:
    python -m src.env_info
"""
import ctypes
import os
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata

from src.config import RESULTS_DIR, SEED

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "threadpoolctl"]


def total_ram_gb():
    try:
        if sys.platform == "win32":
            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MEMSTAT()
            m.dwLength = ctypes.sizeof(MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 1024 ** 3, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    except Exception:
        return "unknown"


def cpu_name():
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def main():
    lines = [
        f"generated_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"os: {platform.platform()}",
        f"cpu: {cpu_name()}",
        f"logical_cpus: {os.cpu_count()}",
        f"ram_gb: {total_ram_gb()}",
        "gpu: not used",
        f"python: {sys.version.split()[0]} ({platform.python_implementation()})",
        f"global_seed: {SEED}",
        "packages:",
    ]
    for p in PACKAGES:
        try:
            lines.append(f"  {p}=={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            lines.append(f"  {p}: not installed")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "environment.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
