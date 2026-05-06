"""
LipSync AI - Local Web App
Portrait image + audio → animated lip sync video

Pipeline:
  Stage 1 — SadTalker  : audio → driving video (head pose + lip motion)
  Stage 2 — LivePortrait: retarget driving motion onto portrait (optional, higher quality)

Usage:
  python app.py
  Then open http://localhost:7860
"""

import os
import sys
import subprocess
import shutil
import time
from pathlib import Path

import gradio as gr

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
SADTALKER_DIR = BASE_DIR / "SadTalker"
LIVEPORTRAIT_DIR = BASE_DIR / "LivePortrait"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# Ensure MPS ops without a kernel fall back to CPU instead of crashing
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------
def _detect_device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


# ---------------------------------------------------------------------------
# Setup check
# ---------------------------------------------------------------------------
def check_setup() -> list[str]:
    issues = []
    if not SADTALKER_DIR.exists():
        issues.append(f"SadTalker not found at {SADTALKER_DIR}  →  run: git clone https://github.com/OpenTalker/SadTalker.git")
    elif not (SADTALKER_DIR / "inference.py").exists():
        issues.append("SadTalker repo incomplete — re-clone it.")
    if not (SADTALKER_DIR / "checkpoints").exists():
        issues.append("SadTalker checkpoints missing  →  see INSTALL.md Step 4")
    if not LIVEPORTRAIT_DIR.exists():
        issues.append(f"LivePortrait not found at {LIVEPORTRAIT_DIR} (optional, skip if not needed)")
    return issues


# ---------------------------------------------------------------------------
# FFmpeg helper
# ---------------------------------------------------------------------------
def _merge_audio(video_path: str, audio_path: str, output_path: str) -> bool:
    """Replace video audio with original audio track via ffmpeg."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", video_path,
        "-i", audio_path,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------
def generate_animation(
    portrait_img: str | None,
    audio_file: str | None,
    use_liveportrait: bool,
    enhancer: str,
    still_mode: bool,
    preprocess_mode: str,
    eye_retargeting: float,
    lip_retargeting: float,
    head_pose_factor: float,
    stitching: bool,
    progress=gr.Progress(track_tqdm=True),
):
    # --- Input validation ---
    if portrait_img is None:
        return None, "❌ Upload a portrait image first."
    if audio_file is None:
        return None, "❌ Upload an audio file first."
    if not SADTALKER_DIR.exists():
        return None, "❌ SadTalker not installed. Follow INSTALL.md."

    run_id = str(int(time.time()))
    run_dir = OUTPUTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    try:
        # ------------------------------------------------------------------ #
        # Stage 1: SadTalker — audio → driving video
        # ------------------------------------------------------------------ #
        progress(0.05, desc="⏳ Stage 1/2: SadTalker generating lip motion…")

        sadtalker_out = run_dir / "sadtalker"
        sadtalker_out.mkdir(exist_ok=True)

        st_cmd = [
            sys.executable,
            str(SADTALKER_DIR / "inference.py"),
            "--driven_audio", str(audio_file),
            "--source_image", str(portrait_img),
            "--result_dir", str(sadtalker_out),
            "--preprocess", preprocess_mode,
            "--expression_scale", "1.0",
        ]
        if still_mode:
            st_cmd.append("--still")
        if enhancer != "none":
            st_cmd += ["--enhancer", enhancer]

        st_proc = subprocess.run(
            st_cmd,
            capture_output=True,
            text=True,
            env=env,
            cwd=str(SADTALKER_DIR),
        )

        if st_proc.returncode != 0:
            error_msg = st_proc.stderr[-3000:] or st_proc.stdout[-1000:]
            return None, f"❌ SadTalker failed:\n\n{error_msg}"

        driven_videos = sorted(sadtalker_out.rglob("*.mp4"))
        if not driven_videos:
            return None, (
                "❌ SadTalker produced no video.\n\n"
                f"stdout:\n{st_proc.stdout[-1000:]}\n"
                f"stderr:\n{st_proc.stderr[-1000:]}"
            )

        driven_video = driven_videos[-1]  # take latest

        # ------------------------------------------------------------------ #
        # Stage 2 (optional): LivePortrait — retarget motion onto portrait
        # ------------------------------------------------------------------ #
        if use_liveportrait and LIVEPORTRAIT_DIR.exists():
            progress(0.55, desc="⏳ Stage 2/2: LivePortrait retargeting…")

            lp_out = run_dir / "liveportrait"
            lp_out.mkdir(exist_ok=True)

            device = _detect_device()

            lp_cmd = [
                sys.executable,
                str(LIVEPORTRAIT_DIR / "inference.py"),
                "-s", str(portrait_img),
                "-d", str(driven_video),
                "--output_dir", str(lp_out),
                "--device", device,
                "--eye_retargeting_multiplier", str(eye_retargeting),
                "--lip_retargeting_multiplier", str(lip_retargeting),
            ]
            if stitching:
                lp_cmd.append("--flag_stitching")
            else:
                lp_cmd.append("--no_flag_stitching")

            lp_proc = subprocess.run(
                lp_cmd,
                capture_output=True,
                text=True,
                env=env,
                cwd=str(LIVEPORTRAIT_DIR),
            )

            lp_videos = sorted(lp_out.rglob("*.mp4"))
            if lp_proc.returncode == 0 and lp_videos:
                final_raw = str(lp_videos[-1])
                final_output = str(run_dir / "output_liveportrait.mp4")
                merged = _merge_audio(final_raw, str(audio_file), final_output)
                if merged and Path(final_output).exists():
                    progress(1.0, desc="✅ Done!")
                    return final_output, (
                        f"✅ Done! — LivePortrait quality\n"
                        f"Device: {device.upper()}  |  "
                        f"Eye: {eye_retargeting}  Lip: {lip_retargeting}  "
                        f"Stitching: {stitching}"
                    )
            # LivePortrait failed — fall through to SadTalker output
            lp_warning = "\n⚠️ LivePortrait step failed, using SadTalker output."
        else:
            lp_warning = ""

        # ------------------------------------------------------------------ #
        # Fallback / SadTalker-only output
        # ------------------------------------------------------------------ #
        progress(0.9, desc="⏳ Merging audio…")
        final_output = str(run_dir / "output_sadtalker.mp4")
        merged = _merge_audio(str(driven_video), str(audio_file), final_output)

        if not merged or not Path(final_output).exists():
            # If ffmpeg not available, just use the SadTalker video directly
            shutil.copy(str(driven_video), final_output)

        progress(1.0, desc="✅ Done!")
        return final_output, f"✅ Done! — SadTalker only{lp_warning}"

    except Exception as exc:
        import traceback
        return None, f"❌ Unexpected error:\n{traceback.format_exc()}"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
setup_issues = check_setup()

_THEME = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="purple",
    neutral_hue="slate",
)

with gr.Blocks(title="🎭 LipSync AI", theme=_THEME, css="""
    .status-box textarea { font-family: monospace; font-size: 13px; }
    footer { display: none !important; }
""") as demo:

    gr.Markdown(
        "# 🎭 LipSync AI\n"
        "Animate any portrait with your audio.  "
        "**SadTalker** handles audio → motion · **LivePortrait** boosts quality."
    )

    # ---- Setup warning ---- #
    if setup_issues:
        warning_md = "### ⚠️ Setup Incomplete\n" + "\n".join(f"- {i}" for i in setup_issues)
        gr.Markdown(warning_md)

    with gr.Row(equal_height=False):

        # ---- Left column: Inputs ---- #
        with gr.Column(scale=1, min_width=320):
            gr.Markdown("### 📥 Inputs")

            portrait_input = gr.Image(
                label="Portrait Image (JPG · PNG)",
                type="filepath",
                sources=["upload"],
                height=260,
            )
            audio_input = gr.Audio(
                label="Audio Driving Source (MP3 · WAV)",
                type="filepath",
                sources=["upload"],
            )

        # ---- Right column: Config ---- #
        with gr.Column(scale=1, min_width=320):
            gr.Markdown("### ⚙️ Configuration")

            with gr.Group():
                gr.Markdown("**SadTalker options**")
                with gr.Row():
                    still_mode = gr.Checkbox(
                        label="Still mode (less head sway)",
                        value=True,
                    )
                    enhancer = gr.Dropdown(
                        choices=["none", "gfpgan"],
                        value="none",
                        label="Face enhancer",
                    )
                preprocess_mode = gr.Radio(
                    choices=["crop", "resize", "full", "extcrop", "extfull"],
                    value="full",
                    label="Preprocess mode",
                    info="'full' keeps full image; 'crop' focuses on face region",
                )

            with gr.Group():
                gr.Markdown("**LivePortrait retargeting**")
                use_liveportrait = gr.Checkbox(
                    label="Enable LivePortrait (requires separate install — see INSTALL.md)",
                    value=False,
                )
                eye_slider = gr.Slider(
                    0.0, 1.5, value=1.0, step=0.05,
                    label="👁️ Eye retargeting intensity",
                )
                lip_slider = gr.Slider(
                    0.0, 1.5, value=1.0, step=0.05,
                    label="👄 Lip retargeting intensity",
                )
                head_pose_slider = gr.Slider(
                    0.0, 2.0, value=1.0, step=0.1,
                    label="🗣️ Head pose intensity",
                    info="Higher = more head movement from driving video",
                )
                stitching_cb = gr.Checkbox(
                    label="Stitching (blend face back onto original background)",
                    value=True,
                )

    # ---- Action button ---- #
    generate_btn = gr.Button(
        "🎬  Generate Animation",
        variant="primary",
        size="lg",
    )

    # ---- Output ---- #
    status_box = gr.Textbox(
        label="Status",
        interactive=False,
        lines=3,
        elem_classes=["status-box"],
    )

    gr.Markdown("### 🎥 Result")
    video_out = gr.Video(
        label="Output Video",
        interactive=False,
        show_download_button=True,
        height=420,
    )

    # ---- Event ---- #
    generate_btn.click(
        fn=generate_animation,
        inputs=[
            portrait_input,
            audio_input,
            use_liveportrait,
            enhancer,
            still_mode,
            preprocess_mode,
            eye_slider,
            lip_slider,
            head_pose_slider,
            stitching_cb,
        ],
        outputs=[video_out, status_box],
    )

    gr.Markdown(
        "---\n"
        "*Running locally — no data leaves your machine. "
        "Generated videos saved to `./outputs/`.*"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n{'='*55}")
    print("  LipSync AI — Local Web App")
    print(f"  Device: {_detect_device().upper()}")
    print(f"  SadTalker: {'✓' if SADTALKER_DIR.exists() else '✗ not found'}")
    print(f"  LivePortrait: {'✓' if LIVEPORTRAIT_DIR.exists() else '✗ not found (optional)'}")
    print(f"  Outputs: {OUTPUTS_DIR}")
    print(f"{'='*55}\n")

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
