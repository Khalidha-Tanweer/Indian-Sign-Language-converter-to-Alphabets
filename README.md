# Real-Time Indian Sign Language (ISL) Recognition Pipeline

Modular, CPU-friendly pipeline designed for **Indian Sign Language (ISL)** across four selectable modes (`IDLE`, `LETTER`, `WORD`, `SENTENCE`).

- **No hardcoded alphabet:** Class labels are read directly from your configured ISL dataset or manifest (original labels are preserved verbatim unless explicitly mapped).
- **One-hand and two-hand tracking:** MediaPipe Tasks `HandLandmarker` runs with `num_hands=2` by default, preserving **handedness** (no forced mirroring), **frame position**, **palm orientation**, **intra-hand geometry**, and **inter-hand relationships**.
- **Separate static & dynamic pathways:**
  - **Static pathway (`STATIC`):** Implemented modularly (`SklearnLandmarkClassifier` + `SignSegmenter`) for held handshapes. Requires a real labelled ISL dataset before training/use.
  - **Dynamic pathway (`DYNAMIC`):** Sequence buffering (`DynamicSequenceBuffer`) and routing (`DualPathwayRouter`) are structurally prepared for movement-based alphabet and future word signs, but **dynamic gesture classification is NOT yet implemented or tested** (`UnimplementedDynamicClassifier` explicitly reports `implemented=False`).

## Dataset Compatibility & Provenance

No dataset is downloaded or fabricated by this repository. Copy [configs/isl_dataset.template.json](configs/isl_dataset.template.json) and record:

- `name`, `source_url`, `licence`, and `citation` for the chosen ISL dataset.
- `task`: `"alphabet"` (initial target) or `"word"` (future extension).
- `media_type`: `"image"`, `"video"`, or `"landmark_csv"`.
- `class_mapping`: leave `{}` to keep original dataset labels verbatim.
- `gesture_types`: optional per-class tags (`"static"` / `"dynamic"`).
- `feature_config`: configurable hand count (`max_hands`: `1` or `2`) and feature groups (`coords`, `geometry`, `position`, `orientation`, `inter_hand`, `presence_mask`).

Supported dataset layouts in `src/sign_lang/dataset.py`:
1. **Folder-per-class:** `root_dir/<original_label>/*.(jpg|jpeg|png|mp4|avi|mov|mkv)`
2. **CSV manifest:** columns `path`, `label`, plus optional `original_label`, `signer_id`, `session_id`, `split` (`train`/`val`/`test`), `gesture_type`, `media_type`.

## Project Layout

- `configs/isl_dataset.template.json` — unfilled ISL dataset metadata & feature config template
- `src/sign_lang/types.py` — multi-hand (`0/1/2`) and dual-pathway data contracts
- `src/sign_lang/features.py` — configurable 1- and 2-hand feature extractor + temporal sequence packer
- `src/sign_lang/landmarks.py` — MediaPipe Tasks `HandLandmarker` wrapper (`video` & `image` modes, `num_hands=2`)
- `src/sign_lang/dataset.py` — configurable ISL image/video/manifest/landmark loader with leakage checks
- `src/sign_lang/dynamic.py` — temporal sequence buffer & pathway router (dynamic classifier is scaffold-only)
- `src/sign_lang/classifier.py` — modular static classifier storing `feature_config` and dataset metadata
- `src/sign_lang/temporal.py` — multi-hand velocity tracker & static-pathway hold segmenter
- `src/sign_lang/assembler.py` — mode-gated `IDLE` / `LETTER` / `WORD` / `SENTENCE` transcript assembler
- `src/sign_lang/evaluate.py` — confusion matrix, accuracy, precision, recall, F1, CER, and WER
- `src/sign_lang/ui.py` — OpenCV HUD rendering 1 or 2 handedness-coded skeletons and pathway status
- `src/sign_lang/pipeline.py` — end-to-end live loop and camera-free `SignLanguageCore`
- `scripts/collect_data.py` — labelled 1- or 2-hand static landmark collector (requires explicit `--labels` or `--dataset-config`)
- `scripts/train.py` — leak-free training & evaluation (explicit splits or `GroupKFold` by `signer_id`)
- `tests/test_pipeline.py` — unit & simulated-stream tests for ISL features, loader, pathways, modes, and metrics

## Setup

Python 3.11, 3.12, and 3.13 are supported (`mediapipe>=0.10.30` includes Python 3.13 wheels).

```powershell
# 1. Create a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install editable package and dependencies
pip install --upgrade pip
pip install -e .

# 3. Download MediaPipe's hand_landmarker.task bundle into models/
#    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## Planned Workflow (Once Dependencies & ISL Dataset Are Ready)

```powershell
# Option A: Record real ISL static landmarks (example only; use your verified ISL labels)
python scripts\collect_data.py --out data\isl_landmarks.csv --signer s01 --session day1 --max-hands 2 --labels "<label1>,<label2>,OTHER"

# Option B: Train & evaluate (leak-free explicit split or signer-grouped GroupKFold)
python scripts\train.py --data data\isl_landmarks.csv --dataset-config configs\isl_dataset.json --out models\isl_static_mlp.joblib --report-out reports\eval.json

# Launch live recognition (static pathway; keep --mirror consistent with training data!)
python -m sign_lang.pipeline --model models\isl_static_mlp.joblib --mode letter --pathway static
```

## Controls

| Key | Action |
|---|---|
| `0` | **IDLE** mode (paused / preview only) |
| `1` | **LETTER** mode (single-symbol output) |
| `2` | **WORD** mode (spells word; pause 1.2 s or `Space` commits) |
| `3` | **SENTENCE** mode (assembles words; pause 3.0 s or `Enter` commits) |
| `Space` | Commit active word |
| `Enter` | Commit active sentence |
| `Backspace` | Delete last character (or last word if current word is empty) |
| `C` | Clear active buffer |
| `Q` / `Esc` | Quit |
