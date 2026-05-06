# LipSync AI — Installation Guide

> **Platform:** macOS (Apple Silicon M-series) · Python 3.10/3.11  
> **Pipeline:** SadTalker (audio → motion) + LivePortrait (quality retargeting, optional)

---

## Prerequisites

```bash
# 1. Homebrew (if not installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# 2. System tools
brew install ffmpeg git python@3.11

# 3. Verify
python3.11 --version   # must be 3.10 or 3.11
ffmpeg -version
```

---

## Step 1 — Clone this repo

```bash
git clone https://github.com/GustavoRxcha/Lipsync-AI.git
cd Lipsync-AI
```

---

## Step 2 — Create Python virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip setuptools wheel
```

---

## Step 3 — Install PyTorch (MPS / Apple Silicon)

Install PyTorch **before** the rest of the requirements so pip picks the right binary.

```bash
# Latest stable with MPS support (check https://pytorch.org for updated command)
pip install torch torchvision torchaudio
```

Verify MPS works:

```python
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
# Expected output: MPS: True
```

---

## Step 4 — Install Python dependencies

```bash
pip install -r requirements.txt
```

> If `insightface` or `onnxruntime` fails on Apple Silicon, try:
> ```bash
> pip install onnxruntime-silicon   # CoreML-accelerated ONNX for M-series
> ```

---

## Step 5 — Clone and set up SadTalker

```bash
# Clone inside the project directory
git clone https://github.com/OpenTalker/SadTalker.git

# Install SadTalker-specific deps
pip install -r SadTalker/requirements.txt
```

### Download SadTalker model weights

```bash
cd SadTalker

# Option A — automatic script (recommended)
bash scripts/download_models.sh

# Option B — manual via huggingface-cli
huggingface-cli download vinthony/SadTalker \
  --local-dir ./checkpoints \
  --include "*.safetensors" "*.pth.tar" "*.pth"

cd ..
```

Expected structure after download:
```
SadTalker/
├── checkpoints/
│   ├── SadTalker_V0.0.2_256.safetensors
│   ├── SadTalker_V0.0.2_512.safetensors
│   └── mapping_00109-model.pth.tar
└── gfpgan/
    └── weights/
        └── GFPGANv1.4.pth          ← needed only if you enable face enhancer
```

---

## Step 6 — (Optional) Clone and set up LivePortrait

LivePortrait adds higher-quality retargeting on top of SadTalker's output.  
Skip this step if you only want SadTalker.

```bash
git clone https://github.com/KwaiVGI/LivePortrait.git

pip install -r LivePortrait/requirements.txt
```

### Download LivePortrait model weights

```bash
huggingface-cli download KwaiVGI/LivePortrait \
  --local-dir ./LivePortrait/pretrained_weights
```

Expected structure:
```
LivePortrait/pretrained_weights/
├── insightface/models/buffalo_l/
├── liveportrait/
│   ├── base_models/
│   │   ├── appearance_feature_extractor.pth
│   │   ├── motion_extractor.pth
│   │   ├── warping_module.pth
│   │   └── spade_generator.pth
│   └── retargeting_models/
│       └── stitching_retargeting_module.pth
```

---

## Step 7 — Run the app

```bash
# Make sure your venv is active
source .venv/bin/activate

# Required env var for Apple Silicon (avoids MPS kernel crashes)
export PYTORCH_ENABLE_MPS_FALLBACK=1

python app.py
```

Open your browser at: **http://localhost:7860**

---

## Usage

1. **Portrait Image** — Upload a JPG/PNG of the face to animate
2. **Audio** — Upload MP3 or WAV (any length; shorter = faster)
3. **Still mode** — Reduces unwanted head movement (recommended for talking head)
4. **Preprocess mode** — `full` keeps the whole image; `crop` focuses on the face
5. **LivePortrait** — Enable only if you completed Step 6
6. **Retargeting sliders** — Tune eye/lip intensity and head pose when LivePortrait is on
7. Click **Generate Animation** and wait (2–10 min on M4 depending on audio length)

Output videos are saved to `./outputs/` and available for download in the UI.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `MPS: False` | Update macOS to 12.3+ and PyTorch to 2.2+ |
| SadTalker crashes with `CUDA error` | Add `export PYTORCH_ENABLE_MPS_FALLBACK=1` |
| `No module named 'basicsr'` | `pip install basicsr` |
| ffmpeg not found | `brew install ffmpeg` |
| `insightface` install fails | `pip install insightface --no-build-isolation` |
| LivePortrait ONNX error on MPS | Face detection runs on CPU automatically — expected |
| Very slow inference | Normal on CPU fallback; MPS is ~5–15x faster than CPU |

---

## Directory structure (after full setup)

```
Lipsync-AI/
├── app.py                  ← main app (run this)
├── requirements.txt
├── INSTALL.md
├── SadTalker/              ← cloned in Step 5
├── LivePortrait/           ← cloned in Step 6 (optional)
├── outputs/                ← generated videos saved here
└── .venv/                  ← Python virtual environment
```

---

## One-liner start (after setup)

```bash
source .venv/bin/activate && PYTORCH_ENABLE_MPS_FALLBACK=1 python app.py
```
