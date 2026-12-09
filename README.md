# Receipt Image Enhancement (Pengolahan Citra Digital – Tugas Akhir)

Enhances photographed receipts (struk) so they look better to humans, OCR better with
Tesseract, and are restored from noise, blur, shadow and faded thermal ink.

Pipeline: gray → illumination correction → denoise → deskew → CLAHE → unsharp mask →
(optional) binarize + cleanup. Flowchart: `report/flowchart.mmd`.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Tesseract
- **Windows**: install from <https://github.com/UB-Mannheim/tesseract/wiki>. In the installer,
  expand *Additional language data* and tick **Indonesian**. Then point to it:
  ```powershell
  setx TESSERACT_CMD "C:\Program Files\Tesseract-OCR\tesseract.exe"
  ```
  (open a new terminal afterwards).
- **Indonesian data by hand**: download `ind.traineddata` from
  <https://github.com/tesseract-ocr/tessdata_fast> and put it in Tesseract's `tessdata` folder
  (`C:\Program Files\Tesseract-OCR\tessdata`), or in `./tessdata/` of this project together
  with `eng.traineddata` (this project's `./tessdata` is used automatically if `TESSDATA_PREFIX`
  is not set).
- **macOS**: `brew install tesseract tesseract-lang`. **Linux**: `sudo apt install tesseract-ocr tesseract-ocr-ind`.
- Check: `tesseract --list-langs` must list `ind` and `eng`.

## Run
```bash
python src/synth.py                # no photos yet? renders clean receipts (clean/, gt/) + degraded copies (input/)
python src/evaluate.py             # metrics.csv, ablation.csv, output/ figures + OCR text
python src/evaluate.py --no-ablation   # faster
streamlit run src/app.py           # interactive UI (batch: upload your own dataset)
```

Using your own data: put photos in `input/` (`struk01.jpg`…), ground-truth text in `gt/struk01.txt`,
and (optional) clean versions with the same filename stem in `clean/` for PSNR/SSIM.
Missing `gt/` or `clean/` files just skip that metric. `synth.py` degrades whatever is in `clean/`
(blur, Gaussian + salt-and-pepper noise, shadow gradient, fading, rotation).

## Outputs
- `results/metrics.csv` – per image + MEAN row: CER/WER, contrast, entropy, sharpness, PSNR/SSIM (before/after)
- `results/ablation.csv` – mean CER/WER with each step off, plus each binarization/denoise method
- `output/compare_<name>.png` – before/after + histograms; `output/enhanced_<name>.png`;
  `output/ocr_<name>_{before,after}.txt`

## Notes
- OCR is always `ind+eng`, `--oem 1 --psm 6`; text is lowercased and whitespace-collapsed before CER/WER.
- Everything is deterministic (fixed seeds in `synth.py`, no randomness in the pipeline).
- Config: `DEFAULT_CONFIG` in `src/pipeline.py`; pass a dict to `enhance(img, config)` to override.

## Testing with your own dataset (UI)
`streamlit run src/app.py` → *Upload files*: add receipt images, optionally one `.txt` ground truth per image
and clean reference images (matched by filename stem, e.g. `struk01.jpg` ↔ `struk01.txt`). Or pick
*Project folders* to use `input/`, `gt/`, `clean/`. Press **Run**; you get CER/WER (clean / degraded / enhanced),
image statistics (mean, std, entropy, min, max, sharpness), histograms, a visual-observation text per image
(auto-generated + your own notes) and a downloadable `metrics.csv` and enhanced images. UI styling follows `docs/DESIGN.md`.
