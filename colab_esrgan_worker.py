"""Remote worker script for batch Real-ESRGAN video upscaling on Google Colab T4 GPU.

Can be executed via:
  1) One-shot test (auto-stops VM):
     colab run --gpu T4 colab_esrgan_worker.py
  2) Multi-file session:
     colab new -s esrgan-t4 --gpu T4
     colab upload -s esrgan-t4 ./my_clip.mp4 /content/input_videos/my_clip.mp4
     colab exec -s esrgan-t4 -f colab_esrgan_worker.py
     colab download -s esrgan-t4 /content/output_videos/my_clip_esrgan_2x.mp4 ./output_videos/
     colab stop -s esrgan-t4
"""

import glob
import os
import site
import shutil
import subprocess
import time

INPUT_DIR = "/content/input_videos"
OUTPUT_DIR = "/content/output_videos"
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/ESRGAN_Videos/output"
MODEL_NAME = os.environ.get("ESRGAN_MODEL", "realesr-animevideov3")
OUTSCALE = os.environ.get("ESRGAN_SCALE", "2")


def check_gpu() -> None:
    print("=== [1/4] Checking Google Colab T4 GPU ===")
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        print("GPU Detected:", res.stdout.strip())
    else:
        print("WARNING: No NVIDIA GPU detected! Ensure '--gpu T4' is enabled.")


def setup_realesrgan() -> None:
    print("\n=== [2/4] Preparing Real-ESRGAN & FFmpeg ===")
    if not os.path.exists("/content/Real-ESRGAN/inference_realesrgan_video.py"):
        subprocess.run(
            "apt-get update -qq && apt-get install -y -qq ffmpeg",
            shell=True,
            check=True,
        )
        subprocess.run(
            "git clone -q https://github.com/xinntao/Real-ESRGAN.git /content/Real-ESRGAN",
            shell=True,
            check=True,
        )
        subprocess.run(
            "pip install -q basicsr facexlib gfpgan ffmpeg-python && "
            "pip install -q -r /content/Real-ESRGAN/requirements.txt",
            shell=True,
            check=True,
        )
        subprocess.run(
            "cd /content/Real-ESRGAN && python setup.py develop -q",
            shell=True,
            check=True,
        )

    # Patch basicsr for torchvision >= 0.18 compatibility
    for sp in site.getsitepackages():
        degradations_py = os.path.join(sp, "basicsr", "data", "degradations.py")
        if os.path.exists(degradations_py):
            with open(degradations_py, "r", encoding="utf-8") as f:
                txt = f.read()
            patched = txt.replace(
                "from torchvision.transforms.functional_tensor import rgb_to_grayscale",
                "from torchvision.transforms.functional import rgb_to_grayscale",
            )
            if patched != txt:
                with open(degradations_py, "w", encoding="utf-8") as f:
                    f.write(patched)
                print(f"[PATCHED] basicsr torchvision compatibility: {degradations_py}")
    print("Real-ESRGAN environment is ready.")


def ensure_input_videos() -> list[str]:
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    exts = ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.mkv", "*.MKV", "*.webm")
    files: list[str] = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(INPUT_DIR, ext)))
    files = sorted(set(files))

    if not files:
        demo_path = os.path.join(INPUT_DIR, "demo_clip_5s_360p.mp4")
        print(
            "\n[INFO] No uploaded clips found in /content/input_videos. "
            "Generating a 5-second (120 frames @ 24fps, 640x360) test clip to benchmark T4 upscaling..."
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x360:rate=24:duration=5",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                demo_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        files = [demo_path]
    return files


def process_videos(video_files: list[str]) -> None:
    print(f"\n=== [3/4] Batch Upscaling {len(video_files)} Video Clip(s) (Model: {MODEL_NAME}, Scale: {OUTSCALE}x) ===")
    drive_mounted = os.path.exists("/content/drive/MyDrive")
    if drive_mounted:
        os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)

    for idx, vpath in enumerate(video_files, 1):
        t0 = time.time()
        vname = os.path.basename(vpath)
        print(f"\n[{idx}/{len(video_files)}] Upscaling: {vname} ...")
        cmd = [
            "python",
            "/content/Real-ESRGAN/inference_realesrgan_video.py",
            "-i",
            vpath,
            "-n",
            MODEL_NAME,
            "-o",
            OUTPUT_DIR,
            "-s",
            str(OUTSCALE),
            "--suffix",
            f"esrgan_{OUTSCALE}x",
        ]
        subprocess.run(cmd, check=True)
        elapsed = time.time() - t0
        print(f"Done: {vname} in {elapsed:.1f}s")

    print("\n=== [4/4] Output Summary ===")
    outputs = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*")))
    for out_file in outputs:
        size_mb = os.path.getsize(out_file) / (1024 * 1024)
        print(f" - {out_file} ({size_mb:.2f} MB)")
        if drive_mounted:
            dst = os.path.join(DRIVE_OUTPUT_DIR, os.path.basename(out_file))
            shutil.copy2(out_file, dst)
            print(f"   -> Saved to Google Drive: {dst}")


if __name__ == "__main__":
    check_gpu()
    setup_realesrgan()
    videos = ensure_input_videos()
    process_videos(videos)
