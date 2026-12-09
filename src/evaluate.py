"""Evaluate the pipeline: OCR accuracy, visual metrics, PSNR/SSIM, ablation, figures.

Usage: python src/evaluate.py [--no-ablation]
"""
import argparse
import os
import re
import sys
from pathlib import Path

import cv2
import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytesseract
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.measure import shannon_entropy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import enhance, to_gray, crop_receipt, DEFAULT_CONFIG  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
OCR_CONFIG = "--oem 1 --psm 6"   # same for every OCR call
OCR_LANG = "ind+eng"

# Tesseract location / language data via env vars (fall back to ./tessdata if present)
if os.environ.get("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
if not os.environ.get("TESSDATA_PREFIX") and (ROOT / "tessdata").is_dir():
    os.environ["TESSDATA_PREFIX"] = str(ROOT / "tessdata")


# ---------- text metrics ----------
def ocr(img):
    return pytesseract.image_to_string(img, lang=OCR_LANG, config=OCR_CONFIG)


def normalize(t):
    return re.sub(r"\s+", " ", t.lower()).strip()


def cer_wer(ref, hyp):
    """(CER, WER) of hyp vs ref after normalization; None if no reference."""
    ref, hyp = normalize(ref), normalize(hyp)
    if not ref:
        return None, None
    return jiwer.cer(ref, hyp), jiwer.wer(ref, hyp)


# ---------- visual metrics ----------
def visual_metrics(img):
    g = to_gray(img)
    return {"mean": float(g.mean()),
            "contrast": float(g.std()),          # contrast = grayscale standard deviation
            "entropy": float(shannon_entropy(g)),
            "min": float(g.min()), "max": float(g.max()),
            "sharpness": float(cv2.Laplacian(g, cv2.CV_64F).var())}


def describe_change(b, a):
    """Rule-based visual observation (Indonesian) from before/after visual_metrics dicts.
    Deterministic and only restates the numbers; confirm by eye."""
    out = []
    d = a["contrast"] - b["contrast"]
    out.append(f"Kontras (std) {'naik' if d > 1 else 'turun' if d < -1 else 'relatif sama'}: "
               f"{b['contrast']:.1f} -> {a['contrast']:.1f}.")
    out.append(f"Rata-rata intensitas {b['mean']:.0f} -> {a['mean']:.0f} "
               f"({'latar lebih terang' if a['mean'] > b['mean'] + 5 else 'latar lebih gelap' if a['mean'] < b['mean'] - 5 else 'kecerahan mirip'}).")
    out.append(f"Rentang intensitas {b['min']:.0f}-{b['max']:.0f} -> {a['min']:.0f}-{a['max']:.0f}"
               f"{' (lebih lebar)' if (a['max'] - a['min']) > (b['max'] - b['min']) + 10 else ''}.")
    de = a["entropy"] - b["entropy"]
    out.append(f"Entropi {b['entropy']:.2f} -> {a['entropy']:.2f}"
               f"{' (informasi/noise berkurang)' if de < -0.3 else ' (lebih banyak variasi intensitas)' if de > 0.3 else ''}.")
    ds = a["sharpness"] / b["sharpness"] if b["sharpness"] else 1
    out.append(f"Ketajaman (var. Laplacian) x{ds:.2f}"
               f"{' - turun, bisa karena noise berkurang, cek tepi huruf secara visual' if ds < 0.8 else ' - naik' if ds > 1.25 else ''}.")
    return " ".join(out)


def fidelity(a, b):
    """PSNR/SSIM of a vs b (resized to b if shapes differ)."""
    a, b = to_gray(a), to_gray(b)
    if a.shape != b.shape:
        a = cv2.resize(a, (b.shape[1], b.shape[0]))
    return peak_signal_noise_ratio(b, a, data_range=255), structural_similarity(b, a, data_range=255)


# ---------- helpers ----------
def read_img(p):
    return cv2.imread(str(p), cv2.IMREAD_COLOR)


def find_same_stem(folder, stem, exts):
    for e in exts:
        p = folder / f"{stem}{e}"
        if p.exists():
            return p
    return None


def read_gt(stem, gt_dir="gt"):
    p = ROOT / gt_dir / f"{stem}.txt"
    return p.read_text(encoding="utf-8") if p.exists() else None


def find_clean_path(stem, clean_dir="clean"):
    return find_same_stem(ROOT / clean_dir, stem, sorted(IMG_EXT)) if clean_dir else None


def find_clean(stem, clean_dir="clean"):
    p = find_clean_path(stem, clean_dir)
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p else None


def word_recall(ref, hyp):
    """Fraction of reference words found in OCR output (multiset match).
    Unlike CER/WER it ignores extra text, so it is fair when gt covers only part of the page."""
    from collections import Counter
    r, h = Counter(normalize(ref).split()), Counter(normalize(hyp).split())
    n = sum(r.values())
    return sum(min(c, h[w]) for w, c in r.items()) / n if n else None


def compare_figure(before, after, path, title):
    """Before/after images on top, grayscale histograms below."""
    fig, ax = plt.subplots(2, 2, figsize=(10, 9), gridspec_kw={"height_ratios": [4, 1.3]})
    for i, (im, name) in enumerate([(before, "Before"), (after, "After")]):
        g = to_gray(im)
        ax[0, i].imshow(g, cmap="gray", vmin=0, vmax=255)
        ax[0, i].set_title(f"{name}\nmean={g.mean():.1f}  std={g.std():.1f}  entropy={shannon_entropy(g):.2f}  "
                           f"min={g.min()}  max={g.max()}", fontsize=9)
        ax[0, i].axis("off")
        ax[1, i].hist(g.ravel(), bins=64, range=(0, 255), color="gray")
        ax[1, i].set_xlabel("intensity")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------- main evaluation ----------
def evaluate_all(files, config=None, save=True, gt_dir="gt", clean_dir="clean", out_dir="output"):
    """Per-image metrics for up to 3 conditions: clean (if clean ref exists), degraded, enhanced."""
    rows = []
    for p in files:
        img = read_img(p)
        out, _ = enhance(img, config)
        texts = {"before": ocr(img), "after": ocr(out)}
        cp = find_clean_path(p.stem, clean_dir)
        if cp is not None:
            texts["clean"] = ocr(read_img(cp))
        row = {"image": p.name}
        gt = read_gt(p.stem, gt_dir)
        for tag, txt in texts.items():
            c, w = cer_wer(gt, txt) if gt else (None, None)
            row[f"cer_{tag}"], row[f"wer_{tag}"] = c, w
            row[f"recall_{tag}"] = word_recall(gt, txt) if gt else None
        for tag, im in (("before", img), ("after", out)):
            for k, v in visual_metrics(im).items():
                row[f"{k}_{tag}"] = v
        clean = find_clean(p.stem, clean_dir)
        if clean is not None:
            # enhanced output is cropped to the receipt, so compare it with the equally cropped clean
            # reference (degraded is compared with the full clean image, so the two are not strictly comparable)
            cfgc = {**DEFAULT_CONFIG, **(config or {})}
            ref_after = crop_receipt(clean) if cfgc["crop"] else clean
            row["psnr_before"], row["ssim_before"] = fidelity(img, clean)
            row["psnr_after"], row["ssim_after"] = fidelity(out, ref_after)
        rows.append(row)
        if save:
            od = ROOT / out_dir
            od.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(od / f"enhanced_{p.stem}.png"), out)
            for tag, txt in texts.items():
                (od / f"ocr_{p.stem}_{tag}.txt").write_text(txt, encoding="utf-8")
            compare_figure(img, out, od / f"compare_{p.stem}.png", p.name)
    return pd.DataFrame(rows)


def ablation(files, gt_dir="gt", clean_dir="clean"):
    """Mean CER/WER with each step off (one at a time) and for each binarization method."""
    base = DEFAULT_CONFIG
    variants = {"clean reference (upper bound)": "clean", "degraded (no processing)": None, "default": {}}
    variants["no crop"] = {"crop": False}
    variants["no deskew"] = {"deskew": False}
    variants["no illumination"] = {"illumination": False}
    variants["no denoise"] = {"denoise": None}
    variants["no contrast (CLAHE)"] = {"contrast": False}
    variants["no sharpen"] = {"sharpen": False}
    for m in ("none", "sauvola", "otsu", "adaptive"):
        variants[f"binarize={m}"] = {"binarize": m}
    variants["binarize=sauvola, no cleanup"] = {"binarize": "sauvola", "cleanup": False}
    for m in ("median", "nlm", "bilateral"):
        variants[f"denoise={m}"] = {"denoise": m}

    imgs = {p: read_img(p) for p in files}
    gts = {p: read_gt(p.stem, gt_dir) for p in files}
    rows, cache = [], {}
    for name, cfg in variants.items():
        # identical effective configs (e.g. default == binarize=none) are only OCR'd once
        key = cfg if isinstance(cfg, str) or cfg is None else tuple(sorted({**DEFAULT_CONFIG, **cfg}.items()))
        if key not in cache:
            cers, wers, recs = [], [], []
            for p, img in imgs.items():
                if gts[p] is None:
                    continue
                if cfg == "clean":
                    cp = find_clean_path(p.stem, clean_dir)
                    if cp is None:
                        continue
                    x = read_img(cp)
                else:
                    x = img if cfg is None else enhance(img, cfg)[0]
                txt = ocr(x)
                c, w = cer_wer(gts[p], txt)
                cers.append(c); wers.append(w); recs.append(word_recall(gts[p], txt))
            cache[key] = (np.mean(cers) if cers else None, np.mean(wers) if wers else None,
                          np.mean(recs) if recs else None)
        rows.append({"variant": name, "mean_cer": cache[key][0], "mean_wer": cache[key][1],
                     "mean_recall": cache[key][2]})
        print(f"  ablation: {name}")
    df = pd.DataFrame(rows)
    if df["mean_cer"].notna().any():
        ref = df.loc[df.variant == "default", "mean_cer"].iloc[0]
        df["delta_cer_vs_default"] = df["mean_cer"] - ref   # >0 = worse than default
    return df


def report(files, title, csv_name, **kw):
    """Run evaluate_all, append a MEAN row, save csv, print per-image + 3-condition summary."""
    df = evaluate_all(files, **kw)
    mean = df.drop(columns="image").mean(numeric_only=True)
    df = pd.concat([df, pd.DataFrame([{"image": "MEAN", **mean.to_dict()}])], ignore_index=True)
    df.to_csv(ROOT / "results" / csv_name, index=False)
    pd.set_option("display.width", 200, "display.max_columns", 50, "display.float_format", "{:.3f}".format)
    print(f"\n=== {title}: per-image metrics ({csv_name}) ===")
    print(df.to_string(index=False))
    rows = []
    for tag, label in (("clean", "clean (upper bound)"), ("before", "degraded (baseline)"), ("after", "enhanced")):
        if f"cer_{tag}" in mean and not np.isnan(mean[f"cer_{tag}"]):
            rows.append({"condition": label, "CER": mean[f"cer_{tag}"], "WER": mean[f"wer_{tag}"],
                         "word_recall": mean[f"recall_{tag}"]})
    print(f"\n=== {title}: mean over {len(files)} images ===")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ablation", action="store_true")
    a = ap.parse_args()
    ext = lambda d: sorted(p for p in (ROOT / d).iterdir() if p.suffix.lower() in IMG_EXT) if (ROOT / d).is_dir() else []
    files, real = ext("input"), ext("input_real")
    if not files and not real:
        sys.exit("input/ is empty. Run: python src/cord.py && python src/synth.py")
    (ROOT / "results").mkdir(exist_ok=True)

    if files:
        report(files, "Synthetic-degraded CORD", "metrics.csv")
        if not a.no_ablation:
            print("\nRunning ablation...")
            ab = ablation(files)
            ref = ab.loc[ab.variant == "default", "mean_cer"].iloc[0]
            ab["delta_cer_vs_default"] = ab["mean_cer"] - ref   # >0 = worse than default
            ab.to_csv(ROOT / "results" / "ablation.csv", index=False)
            print("\n=== Ablation (mean over images with gt) ===")
            print(ab.to_string(index=False))
    if real:  # real phone photos: separate table, no clean reference
        report(real, "Real photos", "metrics_real.csv", gt_dir="gt_real", clean_dir=None, out_dir="output/real")


if __name__ == "__main__":
    main()
