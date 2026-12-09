"""Synthetic degradation: render clean receipts (if none exist) and degrade them.

Usage: python src/synth.py [--n 6]
Writes clean/strukNN.png, gt/strukNN.txt (only if missing) and input/strukNN.png.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONTS = ["/System/Library/Fonts/Supplemental/Courier New.ttf",
         "/System/Library/Fonts/Menlo.ttc",
         "C:/Windows/Fonts/cour.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]

STORES = ["TOKO MAJU JAYA", "WARUNG BU SARI", "MINIMARKET SEJAHTERA", "APOTEK SEHAT SENTOSA",
          "KOPI NUSANTARA", "SUPERMARKET MAKMUR"]
ITEMS = [("Beras Premium 5kg", 68500), ("Minyak Goreng 2L", 36000), ("Gula Pasir 1kg", 17500),
         ("Telur Ayam 1kg", 29000), ("Mie Instan Goreng", 3200), ("Susu UHT 1L", 18900),
         ("Kopi Bubuk 200g", 15500), ("Sabun Mandi", 4800), ("Teh Celup 25s", 8700),
         ("Air Mineral 600ml", 3500), ("Roti Tawar", 15000), ("Sambal Botol", 12300)]


def rp(n):
    return f"{n:,}".replace(",", ".")


def make_receipt_text(rng):
    """Random receipt text in Indonesian-style layout (also used as ground truth)."""
    store = STORES[rng.integers(len(STORES))]
    lines = [store, "Jl. Merdeka No. %d, Pontianak" % rng.integers(1, 200),
             "Tgl: %02d/%02d/2024  %02d:%02d" % (rng.integers(1, 28), rng.integers(1, 12),
                                                 rng.integers(8, 21), rng.integers(0, 59)),
             "-" * 32]
    total = 0
    for i in rng.choice(len(ITEMS), size=rng.integers(5, 9), replace=False):
        name, price = ITEMS[i]
        qty = int(rng.integers(1, 4))
        total += qty * price
        left = f"{qty}x {name}"
        right = rp(qty * price)
        lines.append(left + " " * max(1, 32 - len(left) - len(right)) + right)
    tunai = (total // 50000 + 1) * 50000
    lines += ["-" * 32,
              "TOTAL".ljust(32 - len(rp(total))) + rp(total),
              "TUNAI".ljust(32 - len(rp(tunai))) + rp(tunai),
              "KEMBALI".ljust(32 - len(rp(tunai - total))) + rp(tunai - total),
              "-" * 32, "TERIMA KASIH", "BARANG YANG SUDAH DIBELI", "TIDAK DAPAT DITUKAR"]
    return lines


def render(lines, size=26):
    """Render text onto a white receipt-like canvas (grayscale uint8)."""
    font = next((ImageFont.truetype(f, size) for f in FONTS if Path(f).exists()), ImageFont.load_default())
    lh = int(size * 1.5)
    w = int(size * 0.6 * 32) + 80
    img = Image.new("L", (w, lh * len(lines) + 80), 255)
    d = ImageDraw.Draw(img)
    for i, t in enumerate(lines):
        if i == 0:  # centre the store name
            x = (w - d.textlength(t, font=font)) / 2
        else:
            x = 40
        d.text((x, 40 + i * lh), t, font=font, fill=15)
    return np.array(img)


def degrade(clean, rng, severity=1.0):
    """Mix of degradations (random subset, >=3 of 5) + mild JPEG, on a gray image."""
    h, w = clean.shape
    scale = w / 580.0                      # blur/noise scale with resolution
    on = rng.random(5) < 0.75              # rotate, fade, shadow, blur, noise
    while on.sum() < 3:
        on[rng.integers(5)] = True
    rot, fade, shadow, blur, noise = on
    img = clean.astype(np.float32)
    if rot:                                # slight rotation
        ang = rng.uniform(-4, 4) * severity
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=255, flags=cv2.INTER_LINEAR)
    if fade:                               # lighten ink + squash contrast (thermal fade)
        lo = 110 * severity * rng.uniform(0.6, 1.0)
        img = lo + img * (235 - lo) / 255
    if shadow:                             # linear gradient + soft shadow blob
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        th = rng.uniform(0, 2 * np.pi)
        grad = (np.cos(th) * xx / w + np.sin(th) * yy / h)
        light = 1 - 0.35 * severity * (grad - grad.min()) / (np.ptp(grad) + 1e-6)
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        blob = np.exp(-(((xx - cx) / (0.35 * w)) ** 2 + ((yy - cy) / (0.25 * h)) ** 2))
        light *= 1 - 0.30 * severity * blob
        img *= light
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), 1.2 * severity * max(scale, 1.0))
    if noise:                              # gaussian + salt-and-pepper
        img += rng.normal(0, 8 * severity, img.shape)
        img = np.clip(img, 0, 255)
        sp = rng.random(img.shape)
        img[sp < 0.01 * severity] = 0
        img[sp > 1 - 0.01 * severity] = 255
    img = np.clip(img, 0, 255).astype(np.uint8)
    q = int(rng.integers(70, 93))          # mild JPEG compression (re-decoded, stays lossless on disk)
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_GRAYSCALE)
    return img, dict(rotate=bool(rot), fade=bool(fade), shadow=bool(shadow), blur=bool(blur),
                     noise=bool(noise), jpeg_q=q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6, help="receipts to create if clean/ is empty")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    for sub in ("clean", "gt", "input"):
        (ROOT / sub).mkdir(exist_ok=True)

    cleans = sorted(p for p in (ROOT / "clean").iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not cleans:  # no clean images supplied: render some
        for i in range(a.n):
            rng = np.random.default_rng(a.seed + i)
            lines = make_receipt_text(rng)
            p = ROOT / "clean" / f"struk{i + 1:02d}.png"
            cv2.imwrite(str(p), render(lines))
            (ROOT / "gt" / f"{p.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            cleans.append(p)

    for i, p in enumerate(cleans):
        rng = np.random.default_rng(a.seed + 1000 + i)
        sev = round(float(rng.uniform(0.7, 1.3)), 2)
        out, info = degrade(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), rng, sev)
        cv2.imwrite(str(ROOT / "input" / (p.stem + ".png")), out)  # same stem as the clean one
        print(f"{p.name}: severity {sev} {info}")


if __name__ == "__main__":
    main()
