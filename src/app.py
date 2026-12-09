"""Minimal Streamlit UI: input page -> result page. Run: streamlit run src/app.py
(The batch/statistics version is kept in src/app_full.py.) Styling follows docs/DESIGN.md.
"""
import sys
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
from evaluate import ocr, cer_wer, visual_metrics, describe_change, IMG_EXT  # noqa: E402

st.set_page_config(page_title="Receipt Enhancer", layout="centered")
st.markdown("""
<style>
  * { border-radius: 0 !important; box-shadow: none !important; }
  html, body, .stApp, input, textarea, select, button { font-family: ui-monospace, "SF Mono", SFMono-Regular,
      Menlo, Monaco, "Cascadia Mono", "Segoe UI Mono", "Roboto Mono", monospace !important; }
  [data-testid="stMainBlockContainer"] { max-width: 48rem; padding: 3rem 1.5rem; }
  /* primary button: white background, black text */
  button[kind="primary"], [data-testid="stBaseButton-primary"] { background: #ffffff !important;
      border: 1px solid #ffffff !important; }
  button[kind="primary"] *, [data-testid="stBaseButton-primary"] * { color: #000000 !important; font-weight: 500; }
  button[kind="primary"]:disabled, [data-testid="stBaseButton-primary"]:disabled { opacity: .4; }
  .lbl { font-size: .75rem; font-weight: 500; text-transform: uppercase; letter-spacing: .05em;
         color: #737373; margin: 1.6rem 0 .4rem; }
  .meta { font-size: .75rem; color: #a3a3a3; }
  .ok { color: #34d399; } .bad { color: #f87171; } .warn { color: #fbbf24; }
  h1 { font-size: 1.6rem !important; font-weight: 600 !important; letter-spacing: -.02em; }
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("page", "input")
ss.setdefault("n", 0)          # bumping this resets the uploaders, so old files never need removing


def label(t):
    st.markdown(f'<div class="lbl">{t}</div>', unsafe_allow_html=True)


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def delta(b, a):
    d = a - b
    return f'<span class="{"ok" if d < 0 else "bad"}">{"✓" if d < 0 else "✗"} {d:+.3f}</span>'


def hist_fig(im):
    fig, ax = plt.subplots(figsize=(4, 1.4), facecolor="#0a0a0a")
    ax.set_facecolor("#171717")
    ax.hist(to_gray(im).ravel(), bins=64, range=(0, 255), color="#a3a3a3")
    ax.tick_params(colors="#737373", labelsize=7)
    for s in ax.spines.values():
        s.set_color("#262626")
    fig.tight_layout()
    return fig


st.title("Receipt Enhancer")

# ============================ INPUT PAGE ============================
if ss["page"] == "input":
    label("Receipt images")
    imgs = st.file_uploader("images", type=sorted(e[1:] for e in IMG_EXT), accept_multiple_files=True,
                            label_visibility="collapsed", key=f"img{ss['n']}")
    label("Ground truth (optional)")
    gts = st.file_uploader("Same filename as the image, e.g. struk01.jpg + struk01.txt", type=["txt"],
                           accept_multiple_files=True, key=f"gt{ss['n']}")
    paste = ""
    if len(imgs) == 1 and not gts:
        paste = st.text_area("...or paste it here", height=100, key=f"paste{ss['n']}").strip()
    with st.expander("Pipeline options"):
        c1, c2 = st.columns(2)
        cfg = {
            "crop": c1.checkbox("Crop receipt", DEFAULT_CONFIG["crop"]),
            "illumination": c1.checkbox("Illumination correction", DEFAULT_CONFIG["illumination"]),
            "deskew": c1.checkbox("Deskew", DEFAULT_CONFIG["deskew"]),
            "contrast": c1.checkbox("CLAHE contrast", DEFAULT_CONFIG["contrast"]),
            "sharpen": c1.checkbox("Sharpen", DEFAULT_CONFIG["sharpen"]),
            "cleanup": c1.checkbox("Cleanup (binary only)", DEFAULT_CONFIG["cleanup"]),
            "denoise": c2.selectbox("Denoise", ["median", "nlm", "bilateral", "none"], 0),
            "binarize": c2.selectbox("Binarize", ["none", "sauvola", "otsu", "adaptive"], 0),
        }
    if cfg["denoise"] == "none":
        cfg["denoise"] = None

    if st.button("Run enhancement", type="primary", width="stretch", disabled=not imgs):
        gm = {Path(g.name).stem: g.getvalue().decode("utf-8", "ignore") for g in gts}
        res, bar = [], st.progress(0.0)
        for k, f in enumerate(imgs):
            bar.progress(k / len(imgs), text=f"{k + 1}/{len(imgs)} {f.name}")
            img = decode(f.getvalue())
            out, stages = enhance(img, cfg)
            res.append({"name": f.name, "img": img, "out": out, "stages": stages,
                        "gt": gm.get(Path(f.name).stem) or paste or None,
                        "t_before": ocr(img), "t_after": ocr(out)})
        ss["res"], ss["page"] = res, "result"
        st.rerun()
    if not imgs:
        st.markdown('<div class="meta"><span class="warn">●</span> Add at least one image.</div>',
                    unsafe_allow_html=True)

# ============================ RESULT PAGE ============================
else:
    if st.button("← New input"):
        ss["page"], ss["res"] = "input", None
        ss["n"] += 1                 # fresh, empty uploaders
        st.rerun()

    for r in ss["res"]:
        st.markdown(f'<div class="lbl">{r["name"]}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        for col, im, tag in ((c1, r["img"], "before"), (c2, r["out"], "after")):
            col.image(to_gray(im), caption=tag, width="stretch", clamp=True)
            col.pyplot(hist_fig(im))
            plt.close("all")

        with st.expander("Statistics and visual observation"):
            vb, va = visual_metrics(r["img"]), visual_metrics(r["out"])
            st.dataframe(pd.DataFrame([{"statistic": s, "before": vb[k], "after": va[k]} for s, k in (
                ("mean", "mean"), ("std (contrast)", "contrast"), ("entropy", "entropy"),
                ("min", "min"), ("max", "max"), ("sharpness", "sharpness"))]
            ).set_index("statistic").style.format("{:.2f}"), width="stretch")
            st.markdown(f'<div class="meta">{describe_change(vb, va)}<br>'
                        '† auto-generated from the numbers; confirm by eye.</div>', unsafe_allow_html=True)

        label("OCR vs ground truth")
        if r["gt"]:
            (cb, wb), (ca, wa) = cer_wer(r["gt"], r["t_before"]), cer_wer(r["gt"], r["t_after"])
            if cb is None:
                st.markdown('<div class="meta"><span class="warn">⚠</span> Ground truth is empty.</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="meta">CER {cb:.3f} → {ca:.3f} {delta(cb, ca)} · '
                            f'WER {wb:.3f} → {wa:.3f} {delta(wb, wa)}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="meta"><span class="warn">⚠</span> No ground truth: CER/WER skipped.</div>',
                        unsafe_allow_html=True)
        o1, o2 = st.columns(2)
        o1.text_area("OCR before", r["t_before"], height=220, key=f"b_{r['name']}")
        o2.text_area("OCR after", r["t_after"], height=220, key=f"a_{r['name']}")
        if r["gt"]:
            st.text_area("Ground truth", r["gt"], height=220, key=f"g_{r['name']}")
        st.divider()
