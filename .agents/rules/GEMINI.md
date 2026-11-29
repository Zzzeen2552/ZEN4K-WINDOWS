# 4K Video Upscaler (Real-ESRGAN Local & Google Colab T4) Workspace Rules

## Project Overview
This workspace (`C:\Users\graef\.gemini\antigravity\scratch\colab-video-upscaler`) contains the local web dashboard and Google Colab GPU T4 automation for batch upscaling video clips (5–8s and longer) up to FHD (`1920x1080`), 2K (`2560x1440`), and 4K (`3840x2160`), based on `yuvraj108c/4k-video-upscaler-colab`.

## Key Files
- `dashboard_server.py`: Local HTTP server (`http://localhost:8765`) providing REST APIs for batch video upload, demo clip generation, local FFmpeg upscaling, local Real-ESRGAN NCNN Vulkan (GTX 1050 2GB safe `tile=128`), and remote Google Colab T4 upscaling via `google-colab-cli`.
- `static/index.html`: Single-page dark UI with drag-and-drop multi-file queue, resolution/model/engine selector, live logs, and synchronized Before/After video comparison player.
- `4k_Video_Upscaler_Colab_(Real_ESRGAN).ipynb` & `ESRGAN_4_Video.ipynb`: Ready-to-run Google Colab notebooks with automatic PyTorch 2.x `basicsr` (`functional_tensor`) compatibility patch.
- `colab_esrgan_worker.py` & `execute_esrgan_colab.py`: CLI worker and launcher scripts for `colab` CLI (`colab new --gpu T4`, `colab upload`, `colab exec`, `colab download`, `colab stop`).
- `input_videos/` & `output_videos/`: Default input queue and upscaled output directories.

## Operational Guidelines
- Always verify `colab sessions` returns `No active sessions` and run `colab stop` after any Google Colab GPU job finishes.
- When running local Real-ESRGAN on the host `NVIDIA GeForce GTX 1050 (2048 MiB)`, always keep tiling enabled (`-t 128`) to prevent VRAM out-of-memory errors.
