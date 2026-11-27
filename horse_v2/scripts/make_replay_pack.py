"""HRStracker / fine-tuning: a pack of v2 training images ("memory of the old") — so that fine-tuning on any PC does not
forget PFERD and Horse-30 and can check that.

    python make_replay_pack.py --src D:\\Horse_mo-cap\\dlc\\horse54v2 [--train 3000] [--val 200]

From the full v2 set (~61 thousand images, ~15 GB) --train training images are taken at random (with a fixed seed)
and --val validation images, in proportion to the videos — as many as finetune.py takes at a time anyway. Writes
<data_root>\\dlc\\horse54v2_replay\\ the way the v2 project is laid out: prep_report.json (only the taken images),
hidden_points.json, labeled-data\\<folder>\\ (images + CollectedData). finetune.py takes the images from here if there is
no full v2 project next to it; make_portable.py copies the pack to the portable folder (~1 GB).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horse_points as hp  # noqa: E402
from common import data_root  # noqa: E402

PACK = "horse54v2_replay"
SCORER = "pferd"


def main() -> int:
    import pandas as pd
    from prep_v2 import write_collected
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="full v2 project (prep_report.json, labeled-data)")
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=200)
    args = ap.parse_args()
    src = Path(args.src)
    rep = json.loads((src / "prep_report.json").read_text(encoding="utf-8"))
    hid_all = json.loads((src / "hidden_points.json").read_text(encoding="utf-8"))
    out = data_root() / "dlc" / PACK
    shutil.rmtree(out, ignore_errors=True)
    (out / "labeled-data").mkdir(parents=True)
    rng = np.random.default_rng(0)
    items, hidden, size = [], {}, 0
    for split, want in (("train", args.train), ("val", args.val)):
        its = [it for it in rep["items"] if it["split"] == split and it.get("n")]
        sizes = np.array([it["n"] for it in its], int)
        pick = np.sort(rng.choice(int(sizes.sum()), size=min(want, int(sizes.sum())), replace=False))
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        for k, it in enumerate(its):
            rows = pick[(pick >= starts[k]) & (pick < starts[k] + sizes[k])] - starts[k]
            if len(rows) == 0:
                continue
            df = pd.read_hdf(src / "labeled-data" / it["stem"] / f"CollectedData_{SCORER}.h5").iloc[rows]
            names = [ix[2] for ix in df.index]
            dst = out / "labeled-data" / it["stem"]
            dst.mkdir(parents=True, exist_ok=True)
            for n in names:
                shutil.copy2(src / "labeled-data" / it["stem"] / n, dst / n)
                size += (dst / n).stat().st_size
                key = f"labeled-data/{it['stem']}/{n}"
                if key in hid_all:
                    hidden[key] = hid_all[key]
            write_collected(dst, it["stem"], names, df.to_numpy(float).reshape(len(names), len(hp.POINTS), 2))
            items.append({**it, "n": len(names)})
        print(f"{split}: {sum(i['n'] for i in items if i['split'] == split)} images out of {int(sizes.sum())}", flush=True)
    (out / "hidden_points.json").write_text(json.dumps(hidden), encoding="utf-8")
    (out / "prep_report.json").write_text(json.dumps({"points": hp.POINTS, "source": str(src), "pack": True,
                                                      "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Done: {out} — {size / 1e9:.2f} GB, with hidden points {len(hidden)} images", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
