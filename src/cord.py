"""Fetch a seeded sample of CORD receipts and build ground-truth text.

Source: HF dataset Zarov888/consolidated_receipt_dataset (CORD mirror, CC-BY-4.0).
Only samples.json (annotations) and the N sampled PNGs are downloaded, never the full set.
Usage: python src/cord.py [--n 25] [--seed 42] [--show 3]
Writes clean/cord_XXXXXX.png and gt/cord_XXXXXX.txt
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REPO = "Zarov888/consolidated_receipt_dataset"
RAW = ROOT / "data" / "cord_raw"


def dl(name):
    return hf_hub_download(REPO, name, repo_type="dataset", local_dir=str(RAW))


def boxes_to_lines(dets):
    """Word boxes -> text lines. Sort by y, group by y proximity, then sort each line by x."""
    items = [(d["bounding_box"], d["text"].strip()) for d in dets if d.get("text", "").strip()]
    if not items:
        return []
    # (x_center, y_center, height, text) from normalized [x, y, w, h]
    w = [(b[0] + b[2] / 2, b[1] + b[3] / 2, b[3], t) for b, t in items]
    thr = 0.6 * float(np.median([h for _, _, h, _ in w]))   # same-line tolerance
    w.sort(key=lambda r: r[1])
    lines, cur = [], [w[0]]
    for r in w[1:]:
        if abs(r[1] - np.mean([c[1] for c in cur])) <= thr:
            cur.append(r)
        else:
            lines.append(cur)
            cur = [r]
    lines.append(cur)
    return [" ".join(t for _, _, _, t in sorted(l, key=lambda r: r[0])) for l in lines]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--show", type=int, default=3)
    a = ap.parse_args()
    (ROOT / "clean").mkdir(exist_ok=True)
    (ROOT / "gt").mkdir(exist_ok=True)

    samples = json.load(open(dl("samples.json"), encoding="utf-8"))["samples"]
    idx = sorted(np.random.default_rng(a.seed).choice(len(samples), a.n, replace=False))
    shown = 0
    for i in idx:
        s = samples[i]
        fp = s["filepath"]                       # e.g. data/000123.png
        name = f"cord_{Path(fp).stem}"
        src = dl(fp)
        # normalize to PNG RGB in clean/ (references for PSNR/SSIM)
        Image.open(src).convert("RGB").save(ROOT / "clean" / f"{name}.png")
        dets = s["detections"]["detections"]
        lines = boxes_to_lines(dets)
        (ROOT / "gt" / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
        if shown < a.show:
            im = Image.open(src)
            print(f"\n=== {name}: {im.size[0]}x{im.size[1]} px, {len(dets)} word boxes -> {len(lines)} lines ===")
            print("\n".join(lines[:14]))
            if len(lines) > 14:
                print(f"... (+{len(lines) - 14} more lines)")
            shown += 1
    print(f"\nSaved {a.n} images to clean/ and gt/")


if __name__ == "__main__":
    main()
