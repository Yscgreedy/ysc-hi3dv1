"""Optional torch.compile / CUDA-graph acceleration for Hi3D modules."""
from __future__ import annotations

import os


def ensure_msvc():
    """Make cl.exe and the MSVC environment visible to Triton on Windows."""
    import glob
    import shutil
    import subprocess
    from pathlib import Path

    if os.name != "nt" or shutil.which("cl"):
        return shutil.which("cl") is not None
    roots = [os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")]
    candidates = []
    for root in roots:
        if not root:
            continue
        candidates.extend(str(p) for p in Path(root).glob("Microsoft Visual Studio/*/*/Common7/Tools/VsDevCmd.bat"))
    candidates.sort(reverse=True)
    if not candidates:
        return False
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".bat", delete=False, encoding="utf-8") as handle:
        handle.write('@call "' + candidates[0] + '" -arch=amd64 >nul\r\n@set\r\n')
        script = handle.name
    try:
        out = subprocess.run(["cmd", "/c", script], capture_output=True, text=True, timeout=240)
    except Exception:
        return False
    finally:
        try:
            os.unlink(script)
        except OSError:
            pass
    os.environ["VSLANG"] = "1033"
    os.environ.setdefault("PYTHONUTF8", "1")
    for line in out.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            os.environ[key] = value
    return shutil.which("cl") is not None


def compile_modules(modules, mode):
    """Wrap modules with torch.compile; returns the compiled replacements."""
    if mode in (None, "", "off"):
        return modules
    import torch

    kw = {}
    if mode == "reduce-overhead":
        kw["mode"] = "reduce-overhead"
    elif mode == "max-autotune":
        kw["mode"] = "max-autotune-no-cudagraphs"
    out = []
    for module in modules:
        if module is None:
            out.append(None)
            continue
        try:
            out.append(torch.compile(module, **kw))
        except Exception as error:
            print("[Hi3D] torch.compile unavailable: " + str(error), flush=True)
            out.append(module)
    return out


def graph_hints():
    """Environment tweaks that help CUDA graph capture on Windows."""
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")