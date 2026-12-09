"""Receipt enhancement pipeline. Every step is a pure, deterministic function."""
import cv2
import numpy as np
from skimage.filters import threshold_sauvola

# Default config: works without tuning. Set a step to False/None to switch it off.
DEFAULT_CONFIG = {
    "crop": True,             # find the receipt in the photo and crop/warp to it
    "deskew": True,
    "illumination": True,
    "denoise": "median",      # "median" | "nlm" | "bilateral" | None
    "contrast": True,         # CLAHE
    "sharpen": True,          # unsharp mask
    "binarize": "none",       # "sauvola" | "adaptive" | "otsu" | "none"
    "cleanup": True,          # morphology, only used when binarized
}


def _odd(n):
    n = int(n)
    return n if n % 2 else n + 1


def to_gray(img):
    """BGR/BGRA/gray -> uint8 gray."""
    if img.ndim == 2:
        return img.astype(np.uint8)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _longest_run(profile, frac=0.5):
    """(start, end) of the longest stretch where profile >= frac * max(profile)."""
    on = profile >= frac * profile.max()
    best, i = (0, 0), 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            if j - i > best[1] - best[0]:
                best = (i, j)
            i = j
        else:
            i += 1
    return best


def crop_receipt(img, min_area=0.12, max_area=0.8, min_gap=0.02, min_ratio=1.3):
    """Crop to the receipt ONLY when it clearly sits on a darker background.
    Brightness-threshold the photo, take the bright block's bounding box, and accept it only if
    the box is well filled, doesn't hug 3+ image borders and is much brighter than its surroundings.
    Otherwise the image is returned unchanged: a wrong crop cuts off text and is worse than none
    (many photos are already framed tightly on the receipt)."""
    gray = to_gray(img)
    h, w = gray.shape
    f = 400.0 / max(h, w)                                  # work on a small copy
    sm = cv2.GaussianBlur(cv2.medianBlur(cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), 3),
                          (7, 7), 0)
    sh, sw = sm.shape
    t1 = cv2.threshold(sm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    bright = sm[sm > t1].reshape(-1, 1)
    thresholds = [t1] + ([cv2.threshold(bright, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]] if bright.size else [])
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    for t in thresholds:                                   # normal level first, then a stricter one
        m = (sm > t).astype(np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
        x0, x1 = _longest_run(m.mean(axis=0))
        y0, y1 = _longest_run(m.mean(axis=1))
        if x1 <= x0 or y1 <= y0:
            continue
        area = (x1 - x0) * (y1 - y0) / (sh * sw)
        inside = m[y0:y1, x0:x1].astype(bool)
        gaps = [x0 / sw, (sw - x1) / sw, y0 / sh, (sh - y1) / sh]
        free_sides = sum(g >= min_gap for g in gaps)
        outside = sm[~np.pad(inside, ((y0, sh - y1), (x0, sw - x1)))]
        if not (min_area <= area <= max_area and inside.mean() >= 0.9 and free_sides >= 3 and outside.size):
            continue
        if sm[y0:y1, x0:x1].mean() / max(outside.mean(), 1.0) < min_ratio:
            continue
        pad = 0.01                                          # tiny margin around the box
        X0, X1 = int(max(0, (x0 / sw - pad)) * w), int(min(1, (x1 / sw + pad)) * w)
        Y0, Y1 = int(max(0, (y0 / sh - pad)) * h), int(min(1, (y1 / sh + pad)) * h)
        return img[Y0:Y1, X0:X1]
    return img


def correct_illumination(gray, method="closing", ksize=None):
    """Estimate background, divide it out (removes shadows/gradients), rescale to 0-255."""
    h, w = gray.shape
    if ksize is None:
        ksize = _odd(max(21, min(h, w) // 15))
    pad = ksize  # reflect-pad so borders don't create artifacts
    # median first: salt specks would otherwise survive the closing and brighten the estimate
    src = cv2.copyMakeBorder(cv2.medianBlur(gray, 5), pad, pad, pad, pad, cv2.BORDER_REFLECT)
    if method == "closing":
        # closing with a kernel larger than the strokes erases dark text -> background
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        bg = cv2.morphologyEx(src, cv2.MORPH_CLOSE, k)
        bg = cv2.GaussianBlur(bg, (ksize, ksize), 0)
    else:
        bg = cv2.GaussianBlur(src, (_odd(ksize * 2 + 1), _odd(ksize * 2 + 1)), 0)
    bg = bg[pad:-pad, pad:-pad]
    out = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)
    out = np.clip(out, 0, 1)
    return cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def denoise(gray, method="median"):
    if method == "median":
        return cv2.medianBlur(gray, 3)            # also kills salt-and-pepper
    if method == "nlm":
        return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, 7, 50, 50)
    return gray


def enhance_contrast(gray, clip=2.0, tiles=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


def sharpen(gray, sigma=1.5, amount=1.0):
    """Unsharp mask: gray + amount * (gray - blurred)."""
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)


def binarize(gray, method="sauvola"):
    if method == "sauvola":
        win = _odd(max(15, gray.shape[1] // 25))
        t = threshold_sauvola(gray, window_size=win, k=0.2)
        return ((gray > t) * 255).astype(np.uint8)
    if method == "adaptive":
        win = _odd(max(15, gray.shape[1] // 25))
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, win, 10)
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return gray


def cleanup(binary):
    """Open removes specks, close fills tiny gaps in strokes (text is dark, so swap roles)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    inv = 255 - binary
    inv = cv2.morphologyEx(inv, cv2.MORPH_OPEN, k)
    inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, k)
    return 255 - inv


def estimate_skew(gray, max_angle=10):
    """Skew angle (deg) by projection profile: the rotation whose row sums are most 'peaky'
    (text lines aligned) wins. Works on a shadow-corrected, denoised copy. 0 if unreliable."""
    g = cv2.medianBlur(correct_illumination(gray), 3)
    mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    mask = cv2.resize(mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
    h, w = mask.shape

    def score(a):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_LINEAR)
        return np.var(r.sum(axis=1))

    coarse = max(np.arange(-max_angle, max_angle + 0.01, 1.0), key=score)
    best = max(np.arange(coarse - 1, coarse + 1.01, 0.1), key=score)
    return float(best)


def deskew(img, max_angle=10):
    """Rotate so text lines are horizontal; border filled with white (paper)."""
    angle = estimate_skew(to_gray(img), max_angle)
    if abs(angle) < 0.3:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def enhance(img, config=None):
    """Run the chain per config. Returns (output, {stage_name: image})."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    stages = {}
    x = to_gray(img)
    stages["1_gray"] = x
    if cfg["crop"]:
        x = crop_receipt(x)
        stages["1b_crop"] = x
    if cfg["illumination"]:
        x = correct_illumination(x)
        stages["2_illumination"] = x
    if cfg["denoise"]:
        x = denoise(x, cfg["denoise"])
        stages["3_denoise"] = x
    if cfg["deskew"]:  # after denoise so rotation doesn't smear noise specks
        x = deskew(x)
        stages["4_deskew"] = x
    if cfg["contrast"]:
        x = enhance_contrast(x)
        stages["5_clahe"] = x
    if cfg["sharpen"]:
        x = sharpen(x)
        stages["6_sharpen"] = x
    if cfg["binarize"] and cfg["binarize"] != "none":
        x = binarize(x, cfg["binarize"])
        stages["7_binarize"] = x
        if cfg["cleanup"]:
            x = cleanup(x)
            stages["8_cleanup"] = x
    return x, stages
