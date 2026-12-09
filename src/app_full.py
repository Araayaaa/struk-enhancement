"""Streamlit UI: test the pipeline on your own dataset. Run: streamlit run src/app.py

Visual rules follow docs/DESIGN.md (sharp corners, mono, hairline borders, dark neutral,
colour always paired with a glyph, single centred column).
"""
import io
import sys
import zipfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import enhance, to_gray, DEFAULT_CONFIG  # noqa: E402
from evaluate import (ocr, cer_wer, word_recall, visual_metrics, describe_change, fidelity,  # noqa: E402
                      IMG_EXT, ROOT)

st.set_page_config(page_title="Receipt Enhancer", layout="centered")
st.markdown("""
<style>
  * { border-radius: 0 !important; box-shadow: none !important; }
  html, body, .stApp, input, textarea, select, button { font-family: ui-monospace, "SF Mono", SFMono-Regular,
      Menlo, Monaco, "Cascadia Mono", "Segoe UI Mono", "Roboto Mono", monospace !important; }
  [data-testid="stMainBlockContainer"] { max-width: 48rem; padding: 3rem 1.5rem; }
  .lbl { font-size: .75rem; font-weight: 500; text-transform: uppercase; letter-spacing: .05em;
         color: #737373; margin: 1.6rem 0 .4rem; }
  .meta { font-size: .75rem; color: #a3a3a3; }
  .ok { color: #34d399; } .bad { color: #f87171; } .warn { color: #fbbf24; }
  .box { border: 1px solid #262626; padding: .6rem .8rem; font-size: .8rem; }
  h1 { font-size: 1.6rem !important; font-weight: 600 !important; letter-spacing: -.02em; }
</style>""", unsafe_allow_html=True)


def label(t):
    st.markdown(f'<div class="lbl">{t}</div>', unsafe_allow_html=True)


def delta_html(before, after, lower_better=True):
    """Coloured delta + glyph (never colour alone)."""
    if before is None or after is None or pd.isna(before) or pd.isna(after):
        return ""
    d = after - before
    good = d < 0 if lower_better else d > 0
    return f'<span class="{"ok" if good else "bad"}">{"✓" if good else "✗"} {d:+.3f}</span>'


st.title("Receipt Enhancer")
st.markdown('<div class="meta">enhance → OCR (ind+eng) → compare. Bring your own dataset.</div>',
            unsafe_allow_html=True)

# ---------------- pipeline options ----------------
label("Pipeline")
with st.expander("Steps and methods", expanded=False):
    c1, c2 = st.columns(2)
    cfg = {
        "crop": c1.checkbox("Crop receipt", DEFAULT_CONFIG["crop"]),
        "illumination": c1.checkbox("Illumination correction", DEFAULT_CONFIG["illumination"]),
        "deskew": c1.checkbox("Deskew", DEFAULT_CONFIG["deskew"]),
        "contrast": c1.checkbox("CLAHE contrast", DEFAULT_CONFIG["contrast"]),
        "sharpen": c1.checkbox("Sharpen (unsharp mask)", DEFAULT_CONFIG["sharpen"]),
        "cleanup": c1.checkbox("Morphological cleanup (binary only)", DEFAULT_CONFIG["cleanup"]),
        "denoise": c2.selectbox("Denoise", ["median", "nlm", "bilateral", "none"], 0),
        "binarize": c2.selectbox("Binarize", ["none", "sauvola", "otsu", "adaptive"], 0),
    }
if cfg["denoise"] == "none":
    cfg["denoise"] = None

# ---------------- dataset source ----------------
label("Dataset")
src = st.radio("Source", ["Upload files", "Project folders"], horizontal=True, label_visibility="collapsed")


def stem_map(files):
    return {Path(f.name).stem: f for f in files or []}


def decode(data, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.frombuffer(data, np.uint8), flags)


items = []   # dicts: name, stem, img, gt, clean
if src == "Upload files":
    imgs = st.file_uploader("Receipt images (degraded / photographed)", type=sorted(e[1:] for e in IMG_EXT),
                            accept_multiple_files=True)
    gts = st.file_uploader("Ground-truth text, one .txt per image (same filename, e.g. struk01.txt)",
                           type=["txt"], accept_multiple_files=True)
    cleans = st.file_uploader("Clean reference images (optional: enables PSNR/SSIM and clean upper bound)",
                              type=sorted(e[1:] for e in IMG_EXT), accept_multiple_files=True)
    paste = ""
    if len(imgs or []) == 1 and not gts:
        paste = st.text_area("...or paste ground truth for this image", height=100).strip()
    gm, cm = stem_map(gts), stem_map(cleans)
    for f in imgs or []:
        stem = Path(f.name).stem
        items.append({"name": f.name, "stem": stem, "img": decode(f.getvalue()),
                      "gt": gm[stem].getvalue().decode("utf-8", "ignore") if stem in gm else (paste or None),
                      "clean": decode(cm[stem].getvalue()) if stem in cm else None})
else:
    pick = {"input": ROOT / "input", "gt": ROOT / "gt", "clean": ROOT / "clean"}
    files = sorted(p for p in pick["input"].glob("*") if p.suffix.lower() in IMG_EXT) if pick["input"].is_dir() else []
    n = st.number_input("Max images", 1, max(len(files), 1), min(len(files), 10) or 1) if files else 0
    for p in files[: int(n)]:
        g = pick["gt"] / f"{p.stem}.txt"
        c = next((q for q in pick["clean"].glob(f"{p.stem}.*")), None) if pick["clean"].is_dir() else None
        items.append({"name": p.name, "stem": p.stem, "img": cv2.imread(str(p)),
                      "gt": g.read_text(encoding="utf-8") if g.exists() else None,
                      "clean": cv2.imread(str(c)) if c else None})
    st.markdown(f'<div class="meta">{len(files)} image(s) in input/ · gt/ and clean/ matched by filename</div>',
                unsafe_allow_html=True)

if not items:
    st.markdown('<div class="box"><span class="warn">●</span> Add at least one image to start.</div>',
                unsafe_allow_html=True)
    st.stop()

n_gt, n_cl = sum(i["gt"] is not None for i in items), sum(i["clean"] is not None for i in items)
st.markdown(f'<div class="meta">{len(items)} image(s) · '
            f'<span class="{"ok" if n_gt == len(items) else "warn"}">{"✓" if n_gt == len(items) else "⚠"} {n_gt} with ground truth</span> · '
            f'{n_cl} with clean reference. Missing files only skip that metric.</div>', unsafe_allow_html=True)

sig = (str(sorted(cfg.items(), key=lambda kv: kv[0])), tuple((i["name"], i["img"].shape, i["gt"] is not None,
                                                              i["clean"] is not None) for i in items))


# ---------------- run ----------------
def process(it):
    out, stages = enhance(it["img"], cfg)
    texts = {"before": ocr(it["img"]), "after": ocr(out)}
    if it["clean"] is not None:
        texts["clean"] = ocr(it["clean"])
    row = {"image": it["name"]}
    for tag, t in texts.items():
        c, w = cer_wer(it["gt"], t) if it["gt"] else (None, None)
        row[f"cer_{tag}"], row[f"wer_{tag}"] = c, w
        row[f"recall_{tag}"] = word_recall(it["gt"], t) if it["gt"] else None
    vb, va = visual_metrics(it["img"]), visual_metrics(out)
    for k in vb:
        row[f"{k}_before"], row[f"{k}_after"] = vb[k], va[k]
    if it["clean"] is not None:
        for tag, im in (("before", it["img"]), ("after", out)):
            row[f"psnr_{tag}"], row[f"ssim_{tag}"] = fidelity(im, it["clean"])
    return {"row": row, "out": out, "stages": stages, "texts": texts, "vb": vb, "va": va}


if st.button("Run enhancement + OCR", type="primary", width="stretch"):
    res, bar = {}, st.progress(0.0)
    for k, it in enumerate(items):
        bar.progress(k / len(items), text=f"{k + 1}/{len(items)} {it['name']}")
        res[it["name"]] = process(it)
    bar.empty()
    st.session_state["res"], st.session_state["sig"] = res, sig

res = st.session_state.get("res")
if not res:
    st.stop()
if st.session_state.get("sig") != sig:
    st.markdown('<div class="box"><span class="warn">⚠</span> Settings or files changed since the last run. '
                'Results below are stale; run again.</div>', unsafe_allow_html=True)

df = pd.DataFrame([r["row"] for r in res.values()])
mean = df.drop(columns="image").mean(numeric_only=True)

# ---------------- summary ----------------
label("Summary · mean over images")
if "cer_after" in mean and not np.isnan(mean["cer_after"]):
    rows = [{"condition": lab, "CER": mean.get(f"cer_{t}"), "WER": mean.get(f"wer_{t}"),
             "word recall": mean.get(f"recall_{t}")}
            for t, lab in (("clean", "clean (upper bound)"), ("before", "degraded (baseline)"), ("after", "enhanced"))
            if f"cer_{t}" in mean and not np.isnan(mean[f"cer_{t}"])]
    st.dataframe(pd.DataFrame(rows).set_index("condition").style.format("{:.3f}"), width="stretch")
    st.markdown(f'<div class="meta">CER {delta_html(mean["cer_before"], mean["cer_after"])} · '
                f'WER {delta_html(mean["wer_before"], mean["wer_after"])} (enhanced vs degraded, lower is better). '
                'If gt covers only part of the page, extra OCR text inflates CER/WER; word recall ignores it.</div>',
                unsafe_allow_html=True)
else:
    st.markdown('<div class="box"><span class="warn">⚠</span> No ground truth: CER/WER skipped.</div>',
                unsafe_allow_html=True)

label("Image statistics · mean over images")
stat_rows = [{"statistic": s, "before": mean[f"{k}_before"], "after": mean[f"{k}_after"]}
             for s, k in (("mean", "mean"), ("std (contrast)", "contrast"), ("entropy", "entropy"),
                          ("min", "min"), ("max", "max"), ("sharpness (var. Laplacian)", "sharpness"))]
st.dataframe(pd.DataFrame(stat_rows).set_index("statistic").style.format("{:.2f}"), width="stretch")

# ---------------- per image ----------------
label("Per image")
st.dataframe(df.set_index("image").style.format("{:.3f}", na_rep="–"), width="stretch")

name = st.selectbox("Inspect image", list(res))
r, it = res[name], next(i for i in items if i["name"] == name)


def hist_fig(im, title):
    fig, ax = plt.subplots(figsize=(4, 1.6), facecolor="#0a0a0a")
    ax.set_facecolor("#171717")
    ax.hist(to_gray(im).ravel(), bins=64, range=(0, 255), color="#a3a3a3")
    ax.set_title(title, color="#a3a3a3", fontsize=8)
    ax.tick_params(colors="#737373", labelsize=7)
    for s in ax.spines.values():
        s.set_color("#262626")
    fig.tight_layout()
    return fig


label("Before / after")
c1, c2 = st.columns(2)
for col, im, tag in ((c1, it["img"], "before"), (c2, r["out"], "after")):
    col.image(to_gray(im), caption=tag, width="stretch", clamp=True)
    col.pyplot(hist_fig(im, f"histogram · {tag}"))
    plt.close("all")

label("Statistics · this image")
st.dataframe(pd.DataFrame(
    [{"statistic": s, "before": r["vb"][k], "after": r["va"][k], "Δ": r["va"][k] - r["vb"][k]}
     for s, k in (("mean", "mean"), ("std (contrast)", "contrast"), ("entropy", "entropy"),
                  ("min", "min"), ("max", "max"), ("sharpness", "sharpness"))]
).set_index("statistic").style.format("{:.2f}"), width="stretch")

label("Pengamatan visual")
st.markdown(f'<div class="box">{describe_change(r["vb"], r["va"])}<br>'
            '<span class="meta">† auto-generated from the statistics above; confirm by looking at the images.</span></div>',
            unsafe_allow_html=True)
notes = st.session_state.setdefault("notes", {})
notes[name] = st.text_area("Your visual observation (saved in the CSV download)", notes.get(name, ""),
                           height=90, key=f"note_{name}")

with st.expander("Intermediate stages"):
    for sname, im in r["stages"].items():
        st.image(im, caption=sname, width="stretch", clamp=True)

label("OCR text")
tabs = st.tabs([t for t in ("clean", "before", "after") if t in r["texts"]] + (["ground truth"] if it["gt"] else []))
for tab, t in zip(tabs, [t for t in ("clean", "before", "after") if t in r["texts"]] + ["gt"]):
    tab.text_area(t, it["gt"] if t == "gt" else r["texts"][t], height=240, label_visibility="collapsed",
                  key=f"ocr_{name}_{t}")
if it["gt"]:
    row = r["row"]
    st.markdown(f'<div class="meta">CER {row["cer_before"]:.3f} → {row["cer_after"]:.3f} '
                f'{delta_html(row["cer_before"], row["cer_after"])} · WER {row["wer_before"]:.3f} → '
                f'{row["wer_after"]:.3f} {delta_html(row["wer_before"], row["wer_after"])}</div>',
                unsafe_allow_html=True)

# ---------------- downloads ----------------
label("Export")
out_df = df.copy()
out_df["visual_observation_notes"] = [notes.get(n, "") for n in out_df["image"]]
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as z:
    for n, rr in res.items():
        z.writestr(f"enhanced_{Path(n).stem}.png", cv2.imencode(".png", rr["out"])[1].tobytes())
        for tag, t in rr["texts"].items():
            z.writestr(f"ocr_{Path(n).stem}_{tag}.txt", t)
d1, d2 = st.columns(2)
d1.download_button("metrics.csv", out_df.to_csv(index=False), "metrics.csv", "text/csv", width="stretch")
d2.download_button("enhanced images + OCR (.zip)", buf.getvalue(), "enhanced.zip", width="stretch")
