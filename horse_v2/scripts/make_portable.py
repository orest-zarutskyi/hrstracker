"""HRStracker: a separate folder with the app — its own environment, its own models, without training data.

Run by a wrapper .bat in horse_v2 (it also copies the large folders with robocopy):
    python make_portable.py --dst <folder> --plan     — what goes where, how much space (before copying)
    python make_portable.py --dst <folder> --finish   — models, results, paths.json, launch, check

New folder:
  dlc_env\\           — DeepLabCut environment (Python 3.12, torch, SuperAnimal weights) + PySide6 from Python MoCap Studio:
                       it now runs the window, the network and the solver (the heavy Python MoCap Studio is not needed);
  horse_v2\\          — code: window (with its own style and icons), scripts, Maya, bat files;
  data\\dlc\\<project>\\ — own models: only the best snapshot and pytorch_config.yaml (horse54v2, horse54ft, horse54);
  data\\dlc\\horse54v2_replay\\ — v2 image pack for fine-tuning (~1 GB, make_replay_pack.py), if present;
  data\\horse_mocap_v2, data\\horse_mocap — window results (keypoints, skeletons, .ma scenes, own frame labels);
  HRStracker.bat, HRStracker (debug console).bat — launch.
Not copied: PFERD, Horse-30, training frames and sets (labeled-data, training-datasets), measurements, old snapshots.
"Memory of the old" for fine-tuning — the horse54v2_replay pack (3200 v2 images); without it finetune.py will warn.
Paths inside pytorch_config.yaml (desktop, D:\\Horse_mo-cap) are rewritten to the new folder; the network does not
need them (checked), so the folder can be moved or handed over whole: all launch paths are relative.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import data_root  # noqa: E402

SRC_HORSE = Path(__file__).resolve().parent.parent            # ...\MoCapStudio_portable\horse_v2
SRC_ROOT = SRC_HORSE.parent                                   # ...\MoCapStudio_portable
PROJECTS = ("horse54v2", "horse54ft", "horse54")
OUTPUTS = ("horse_mocap_v2", "horse_mocap")
REPLAY = Path("dlc") / "horse54v2_replay"                    # v2 image pack for fine-tuning
PYSIDE = ("PySide6", "shiboken6")


def dir_size(p: Path) -> int:
    total = 0
    for root, dirs, files in os.walk(p):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def epoch(p: Path) -> int:
    m = re.search(r"(\d+)\.pt$", p.name)
    return int(m.group(1)) if m else -1


def pick_snapshots(train: Path) -> list[Path]:
    """Best snapshot of the keypoint network (or the last one) and the best detector snapshot, if it was trained."""
    out = []
    for det in (False, True):
        snaps = [p for p in train.glob("snapshot-*.pt") if p.name.startswith("snapshot-detector") == det]
        best = [p for p in snaps if "-best-" in p.name]
        if best:
            out.append(max(best, key=epoch))
        elif snaps:
            out.append(max(snaps, key=epoch))
    return out


def model_files(data_src: Path) -> list[tuple[Path, Path]]:
    """[(from where, to where relative to data)] for the models."""
    files = []
    vid = sorted(p.name for p in (data_src / "dlc").glob("horse54vid_*"))     # networks "for this video"
    for proj in (*PROJECTS, *vid):
        folders = sorted((data_src / "dlc" / proj / "dlc-models-pytorch").glob("iteration-*/*shuffle1/train"))
        if not folders:
            continue
        train = folders[-1]
        rel = train.relative_to(data_src)
        for f in [train / "pytorch_config.yaml", *pick_snapshots(train)]:
            if f.exists():
                files.append((f, rel / f.name))
        cfg = data_src / "dlc" / proj / "config.yaml"
        if cfg.exists():
            files.append((cfg, Path("dlc") / proj / "config.yaml"))
    return files


def rewrite_paths(text: str, pairs: list[tuple[Path, Path]]) -> str:
    """Old absolute paths -> new ones, in any spelling (\\, /, \\\\), case-insensitive."""
    for old, new in pairs:
        o, n = str(old), str(new)
        for a, b in ((o, n), (o.replace("\\", "/"), n.replace("\\", "/")),
                     (o.replace("\\", "\\\\"), n.replace("\\", "\\\\"))):
            text = re.sub(re.escape(a), lambda _m, b=b: b, text, flags=re.IGNORECASE)
    return text


def plan(dst: Path, data_src: Path) -> int:
    print(f"\nFrom: {SRC_ROOT}\n      models and results: {data_src}\nTo:   {dst}\n", flush=True)
    parts = [("dlc_env environment (Python, torch, DeepLabCut, SuperAnimal weights)", dir_size(SRC_ROOT / "dlc_env"))]
    sp = SRC_ROOT / "python" / "Lib" / "site-packages"
    parts.append(("PySide6 for the window", sum(dir_size(sp / p) for p in PYSIDE)))
    parts.append(("horse_v2 code (window, style, icons)", dir_size(SRC_HORSE)))
    models = model_files(data_src)
    parts.append((f"own models ({', '.join(sorted({str(r.parts[1]) for _, r in models}))})",
                  sum(f.stat().st_size for f, _ in models)))
    if (data_src / REPLAY).exists():
        parts.append(("v2 image pack for fine-tuning", dir_size(data_src / REPLAY)))
    parts.append(("window results and own labels", sum(dir_size(data_src / o) for o in OUTPUTS if (data_src / o).exists())))
    total = sum(s for _, s in parts)
    for name, s in parts:
        print(f"  {s / 1e9:6.2f} GB  {name}", flush=True)
    dst.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dst).free
    print(f"  ------\n  {total / 1e9:6.2f} GB  total; free on disk {free / 1e9:.1f} GB", flush=True)
    print("\nNot copied: PFERD, Horse-30, training frames and sets, measurements, old model snapshots.\n"
          "The desktop is not touched. A clean copy of MoCap Studio (Documents\\cloud\\mocap) takes Python and weights\n"
          "from the desktop — do not delete MoCapStudio_portable entirely, only horse and horse_v2 can be deleted.", flush=True)
    if total > free - 1e9:
        print("\nERROR: not enough space.", flush=True)
        return 1
    return 0


def finish(dst: Path, data_src: Path) -> int:
    dst_data = dst / "data"
    pairs = [(data_src, dst_data), (SRC_ROOT, dst)]
    n = 0
    for src, rel in model_files(data_src):
        out = dst_data / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix in (".yaml", ".yml"):
            out.write_text(rewrite_paths(src.read_text(encoding="utf-8"), pairs), encoding="utf-8")
        else:
            shutil.copy2(src, out)
        n += 1
    print(f"Models: {n} files -> {dst_data / 'dlc'}", flush=True)
    if (data_src / REPLAY).exists():
        shutil.copytree(data_src / REPLAY, dst_data / REPLAY, dirs_exist_ok=True)
        print(f"v2 image pack: {REPLAY} -> {dst_data / REPLAY}", flush=True)
    for o in OUTPUTS:
        if (data_src / o).exists():
            shutil.copytree(data_src / o, dst_data / o, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.tmp.npz", "*.part"))
            print(f"Results: {o} -> {dst_data / o}", flush=True)
    (dst / "horse_v2").mkdir(parents=True, exist_ok=True)
    # the path is relative: the folder can be moved or handed over whole — the data will be found next to it
    (dst / "horse_v2" / "paths.json").write_text(json.dumps({"data_root": "..\\data"}, indent=2), encoding="utf-8")
    print("horse_v2\\paths.json: data_root = ..\\data (the data folder is next to it)", flush=True)
    (dst / "HRStracker.bat").write_bytes(
        b'@echo off\r\ncd /d "%~dp0"\r\nstart "" "%~dp0dlc_env\\python\\pythonw.exe" "%~dp0horse_v2\\app\\horse_app.py"\r\n')
    (dst / "HRStracker (debug console).bat").write_bytes(
        b'@echo off\r\nchcp 65001 >nul\r\ncd /d "%~dp0"\r\nset PYTHONUTF8=1\r\n'
        b'"%~dp0dlc_env\\python\\python.exe" "%~dp0horse_v2\\app\\horse_app.py"\r\npause\r\n')
    print("Launch: HRStracker.bat (and debug console) in the new folder", flush=True)

    py = dst / "dlc_env" / "python" / ("python.exe" if os.name == "nt" else "bin/python")
    code = ("import PySide6.QtWidgets, cv2, numpy, scipy, torch, deeplabcut; "
            "print('PySide6', PySide6.__version__, '| torch', torch.__version__, '| GPU', torch.cuda.is_available())")
    print("\nChecking the new folder's environment (deeplabcut loads in ~20 s)...", flush=True)
    r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    out = (r.stdout + r.stderr).strip().splitlines()
    print("  " + (out[-1] if out else "(empty)"), flush=True)
    if r.returncode != 0:
        print("ERROR: the new folder's environment does not start — send me these lines.", flush=True)
        return 1
    missing = [m for m in PROJECTS[:1] if not any((dst_data / "dlc" / m).rglob("snapshot-*.pt"))]
    if missing:
        print(f"WARNING: no model {', '.join(missing)} — \"Ours v2\" will not work in the new folder.", flush=True)
    print(f"\nDone: {dst}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", required=True)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--finish", action="store_true")
    args = ap.parse_args()
    dst = Path(args.dst).resolve()
    data_src = data_root()
    if dst == SRC_ROOT or SRC_ROOT in dst.parents:
        print("ERROR: the new folder must not be inside the old one.", flush=True)
        return 1
    if args.plan:
        return plan(dst, data_src)
    if args.finish:
        return finish(dst, data_src)
    ap.error("--plan or --finish is required")
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print("\nERROR. Tell me what failed.", flush=True)
        sys.exit(1)
