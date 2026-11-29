"""Local Web Dashboard Server for 4K Video Upscaler (Real-ESRGAN Colab T4 + Local GPU).

Inspired by yuvraj108c/4k-video-upscaler-colab:
  https://github.com/yuvraj108c/4k-video-upscaler-colab
Supports:
  - Resolutions: FHD (1920 x 1080), 2k (2560 x 1440), 4k (3840 x 2160), 2 x original, 3 x original, 4 x original
  - Models: RealESRGAN_x4plus, RealESRGAN_x4plus_anime_6B, realesr-animevideov3
  - Engines:
      1) colab_t4     : Cloud GPU T4 via google-colab-cli (auto-provision, batch upscale, download, auto-stop)
      2) local_vulkan : Local GPU (GTX 1050 2GB safe tiling) via realesrgan-ncnn-vulkan + FFmpeg
      3) local_ffmpeg : Instant local FFmpeg Lanczos + Unsharp detail enhancement
"""

import glob
import io
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

PORT = int(os.environ.get("DASHBOARD_PORT", "8765"))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
INPUT_DIR = os.path.join(BASE_DIR, "input_videos")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_videos")
BIN_DIR = os.path.join(BASE_DIR, "bin")
TEMP_DIR = os.path.join(BASE_DIR, "temp_frames")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BIN_DIR, exist_ok=True)

VULKAN_ZIP_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
    "realesrgan-ncnn-vulkan-20220424-windows.zip"
)
VULKAN_EXE = os.path.join(BIN_DIR, "realesrgan-ncnn-vulkan.exe")


def find_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    winget_base = os.path.expanduser(r"~\AppData\Local\Microsoft\WinGet\Packages")
    if os.path.exists(winget_base):
        matches = glob.glob(os.path.join(winget_base, "**", f"{name}.exe"), recursive=True)
        if matches:
            return matches[0]
    return name


FFMPEG_BIN = find_binary("ffmpeg")
FFPROBE_BIN = find_binary("ffprobe")


class DashboardState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.job_status = "idle"  # idle | running | completed | error
        self.job_title = "Siap memproses video"
        self.progress_pct = 0
        self.current_clip = 0
        self.total_clips = 0
        self.logs: list[str] = [
            "[SYSTEM] 4K Video Upscaler Local Dashboard aktif.",
            "[SYSTEM] Mendukung Cloud GPU (Colab T4) & Local GPU (GTX 1050 Vulkan / FFmpeg).",
        ]
        self.cancel_requested = False
        self.active_proc: subprocess.Popen | None = None
        self.colab_usage_text = "Klik 'Cek CU & Sesi' untuk memuat info saldo Colab."
        self.colab_sessions_text = "Belum diperiksa"
        self.local_gpu_name = self._detect_local_gpu()
        self.pending_oauth_flow = None
        self.pending_oauth_url = ""

    def _detect_local_gpu(self) -> str:
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip().splitlines()[0]
        except Exception:
            pass
        return "CPU / Integrated GPU"

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > 400:
                self.logs = self.logs[-400:]

    def set_progress(self, pct: int, title: str | None = None) -> None:
        with self.lock:
            self.progress_pct = max(0, min(100, int(pct)))
            if title is not None:
                self.job_title = title


STATE = DashboardState()


def check_colab_token_exists() -> bool:
    try:
        from colab_cli.auth import _get_token_from_keyring

        tok = _get_token_from_keyring()
        return bool(tok)
    except Exception:
        return False


def probe_video(path: str) -> dict:
    info = {
        "name": os.path.basename(path),
        "size_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
        "width": 0,
        "height": 0,
        "duration": 0.0,
        "fps": 0.0,
        "frames": 0,
        "has_audio": False,
        "audio_codec": "",
        "mtime": int(os.path.getmtime(path)),
    }
    try:
        cmd = [
            FFPROBE_BIN,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
            path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            v_streams = [s for s in streams if s.get("codec_type") == "video"]
            a_streams = [s for s in streams if s.get("codec_type") == "audio"]
            if a_streams:
                info["has_audio"] = True
                info["audio_codec"] = str(a_streams[0].get("codec_name", "audio"))
            if v_streams:
                st = v_streams[0]
                info["width"] = int(st.get("width", 0))
                info["height"] = int(st.get("height", 0))
                r_fps = st.get("r_frame_rate", "0/1")
                if "/" in r_fps:
                    num, den = r_fps.split("/", 1)
                    info["fps"] = round(float(num) / max(float(den), 1.0), 2)
                else:
                    info["fps"] = round(float(r_fps or 0), 2)
                nb = st.get("nb_frames")
                if nb and str(nb).isdigit():
                    info["frames"] = int(nb)
            fmt = data.get("format", {})
            dur = float(fmt.get("duration", 0.0) or 0.0)
            info["duration"] = round(dur, 2)
            if info["frames"] == 0 and dur > 0 and info["fps"] > 0:
                info["frames"] = int(round(dur * info["fps"]))
    except Exception:
        pass
    return info


def list_videos(folder: str, url_prefix: str) -> list[dict]:
    exts = ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.mkv", "*.MKV", "*.webm", "*.WEBM")
    files: list[str] = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, ext)))
    files = sorted(set(files), key=lambda p: os.path.getmtime(p), reverse=True)
    result = []
    for f in files:
        meta = probe_video(f)
        meta["url"] = f"{url_prefix}/{urllib.parse.quote(meta['name'])}"
        result.append(meta)
    return result


def compute_target_dimensions(orig_w: int, orig_h: int, resolution: str) -> tuple[int, int, int]:
    if orig_w <= 0 or orig_h <= 0:
        orig_w, orig_h = 640, 360

    presets = {
        "FHD (1920 x 1080)": (1920, 1080),
        "2k (2560 x 1440)": (2560, 1440),
        "4k (3840 x 2160)": (3840, 2160),
        "2 x original": (orig_w * 2, orig_h * 2),
        "3 x original": (orig_w * 3, orig_h * 3),
        "4 x original": (orig_w * 4, orig_h * 4),
    }
    tw, th = presets.get(resolution, (orig_w * 2, orig_h * 2))
    # Preserve portrait orientation if video is vertical
    if orig_w < orig_h and resolution in ("FHD (1920 x 1080)", "2k (2560 x 1440)", "4k (3840 x 2160)"):
        tw, th = th, tw
    # Ensure even dimensions for H.264 yuv420p
    tw = (tw // 2) * 2
    th = (th // 2) * 2
    scale_factor = max(2, min(4, int(round(max(tw / orig_w, th / orig_h)))))
    return tw, th, scale_factor


def ensure_vulkan_installed() -> bool:
    if os.path.exists(VULKAN_EXE):
        return True
    STATE.log("[VULKAN] Mengunduh Real-ESRGAN NCNN Vulkan portable untuk Windows (~40 MB)...")
    STATE.set_progress(5, "Mengunduh Real-ESRGAN NCNN Vulkan...")
    zip_path = os.path.join(BIN_DIR, "realesrgan-vulkan.zip")
    try:
        req = urllib.request.Request(VULKAN_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as out_f:
            total = int(resp.headers.get("Content-Length", "0") or "0")
            downloaded = 0
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int((downloaded / total) * 100)
                    STATE.set_progress(min(25, max(5, pct // 4)), f"Mengunduh Real-ESRGAN Vulkan ({pct}%)...")
        STATE.log("[VULKAN] Mengekstrak paket Real-ESRGAN NCNN Vulkan...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(BIN_DIR)
        os.remove(zip_path)
        if not os.path.exists(VULKAN_EXE):
            matches = glob.glob(os.path.join(BIN_DIR, "**", "realesrgan-ncnn-vulkan.exe"), recursive=True)
            if matches:
                src_dir = os.path.dirname(matches[0])
                for item in os.listdir(src_dir):
                    shutil.move(os.path.join(src_dir, item), os.path.join(BIN_DIR, item))
        STATE.log("[VULKAN] Real-ESRGAN NCNN Vulkan siap digunakan di GTX 1050!")
        return os.path.exists(VULKAN_EXE)
    except Exception as exc:
        STATE.log(f"[ERROR] Gagal mengunduh Real-ESRGAN Vulkan: {exc}")
        return False


def upscale_clip_local_ffmpeg(
    in_path: str, out_path: str, resolution: str, fps_opt: str, clip_idx: int, total_clips: int
) -> None:
    meta = probe_video(in_path)
    tw, th, _ = compute_target_dimensions(meta["width"], meta["height"], resolution)
    STATE.log(
        f"[FFMPEG-FAST] ({clip_idx}/{total_clips}) Upscaling {meta['name']} "
        f"({meta['width']}x{meta['height']} -> {tw}x{th}) dengan Lanczos + Contrast Adaptive Unsharp..."
    )
    STATE.set_progress(5, f"[{clip_idx}/{total_clips}] Memulai FFmpeg Upscaling {meta['name']} -> {tw}x{th}...")

    os.makedirs(TEMP_DIR, exist_ok=True)
    tmp_out = os.path.join(TEMP_DIR, f"_tmp_encode_{os.path.basename(out_path)}")
    if os.path.exists(tmp_out):
        os.remove(tmp_out)

    vf = f"scale={tw}:{th}:flags=lanczos,unsharp=5:5:0.85:3:3:0.4"
    cmd = [
        FFMPEG_BIN,
        "-nostdin",
        "-y",
        "-progress",
        "pipe:1",
        "-nostats",
        "-i",
        in_path,
        "-vf",
        vf,
    ]
    target_fps = meta["fps"] or 24.0
    if fps_opt and str(fps_opt).isdigit():
        target_fps = float(fps_opt)
        cmd.extend(["-r", str(int(target_fps))])

    total_expected_frames = max(1, int(round((meta["duration"] or 5.0) * target_fps)))
    dur_us = max(1.0, (meta["duration"] or 5.0) * 1_000_000.0)

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "copy",
            tmp_out,
        ]
    )

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    STATE.active_proc = proc
    cur_frame = 0
    if proc.stdout:
        for line in proc.stdout:
            if STATE.cancel_requested:
                proc.terminate()
                raise RuntimeError("Dibatalkan oleh pengguna.")
            line_s = line.strip()
            if line_s.startswith("frame="):
                m = re.search(r"frame=\s*(\d+)", line_s)
                if m:
                    cur_frame = int(m.group(1))
                    frac = min(0.98, cur_frame / total_expected_frames)
                    base_pct = int(((clip_idx - 1) / total_clips) * 100)
                    clip_pct = int(frac * (100 / total_clips))
                    STATE.set_progress(
                        max(6, base_pct + clip_pct),
                        f"[{clip_idx}/{total_clips}] Upscaling {meta['name']} -> {tw}x{th} ({cur_frame}/{total_expected_frames} frame)",
                    )
            elif line_s.startswith("out_time_us="):
                m = re.search(r"out_time_us=\s*(\d+)", line_s)
                if m:
                    out_us = int(m.group(1))
                    frac = min(0.98, out_us / dur_us)
                    base_pct = int(((clip_idx - 1) / total_clips) * 100)
                    clip_pct = int(frac * (100 / total_clips))
                    STATE.set_progress(
                        max(6, base_pct + clip_pct),
                        f"[{clip_idx}/{total_clips}] Upscaling {meta['name']} -> {tw}x{th} ({int(frac*100)}%)",
                    )
    ret = proc.wait()
    STATE.active_proc = None
    if ret != 0 or not os.path.exists(tmp_out):
        raise RuntimeError(f"FFmpeg keluar dengan kode {ret}")

    # Atomic replace into output_videos only after moov atom (+faststart) is completely written
    os.replace(tmp_out, out_path)


def upscale_clip_local_vulkan(
    in_path: str, out_path: str, resolution: str, model: str, clip_idx: int, total_clips: int
) -> None:
    if not ensure_vulkan_installed():
        raise RuntimeError("Real-ESRGAN NCNN Vulkan belum tersedia.")

    meta = probe_video(in_path)
    tw, th, scale_factor = compute_target_dimensions(meta["width"], meta["height"], resolution)

    vulkan_model_map = {
        "RealESRGAN_x4plus": ("realesrgan-x4plus", 4),
        "RealESRGAN_x4plus_anime_6B": ("realesrgan-x4plus-anime", 4),
        "realesr-animevideov3": ("realesr-animevideov3", scale_factor),
    }
    v_model, v_scale = vulkan_model_map.get(model, ("realesr-animevideov3", scale_factor))

    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR, ignore_errors=True)
    raw_frames = os.path.join(TEMP_DIR, "raw")
    up_frames = os.path.join(TEMP_DIR, "up")
    os.makedirs(raw_frames, exist_ok=True)
    os.makedirs(up_frames, exist_ok=True)

    try:
        STATE.log(f"[VULKAN] ({clip_idx}/{total_clips}) Mengekstrak frame dari {meta['name']}...")
        STATE.set_progress(
            int(((clip_idx - 1) / total_clips) * 100) + 5,
            f"[{clip_idx}/{total_clips}] Mengekstrak frame {meta['name']}...",
        )
        subprocess.run(
            [FFMPEG_BIN, "-y", "-i", in_path, "-qscale:v", "2", os.path.join(raw_frames, "frame_%06d.jpg")],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        total_f = len(glob.glob(os.path.join(raw_frames, "*.jpg")))
        tile_size = "256" if v_model == "realesr-animevideov3" else "192"
        STATE.log(
            f"[VULKAN] Memproses {total_f} frame di GPU Lokal ({STATE.local_gpu_name}) "
            f"| Model: {v_model} ({v_scale}x) | Tile: {tile_size} (Aman untuk VRAM 2GB)..."
        )

        cmd = [
            VULKAN_EXE,
            "-i",
            raw_frames,
            "-o",
            up_frames,
            "-n",
            v_model,
            "-s",
            str(v_scale),
            "-t",
            tile_size,
            "-f",
            "jpg",
        ]
        # CRITICAL: Use DEVNULL for stdout/stderr so the 4KB Windows pipe buffer never fills up and deadlocks at 8%!
        proc = subprocess.Popen(
            cmd,
            cwd=BIN_DIR,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        STATE.active_proc = proc

        while proc.poll() is None:
            if STATE.cancel_requested:
                proc.terminate()
                raise RuntimeError("Dibatalkan oleh pengguna.")
            done_f = len(glob.glob(os.path.join(up_frames, "*.jpg")))
            if total_f > 0:
                frac = done_f / total_f
                base_pct = int(((clip_idx - 1) / total_clips) * 100)
                clip_pct = int(frac * (85 / total_clips))
                STATE.set_progress(
                    base_pct + 5 + clip_pct,
                    f"[{clip_idx}/{total_clips}] Real-ESRGAN GTX 1050: {done_f}/{total_f} frame ({int(frac*100)}%)",
                )
            time.sleep(0.5)

        ret = proc.wait()
        STATE.active_proc = None
        if ret != 0:
            raise RuntimeError(f"realesrgan-ncnn-vulkan gagal (kode {ret})")

        STATE.log(f"[VULKAN] Menggabungkan {total_f} frame ke resolusi {tw}x{th} ({meta['fps'] or 24} fps) + audio...")
        STATE.set_progress(95, f"[{clip_idx}/{total_clips}] Menggabungkan {total_f} frame ke MP4 ({tw}x{th})...")
        fps_str = str(meta["fps"] if meta["fps"] > 0 else 24)
        tmp_out = os.path.join(TEMP_DIR, f"_tmp_vulkan_{os.path.basename(out_path)}")
        stitch_cmd = [
            FFMPEG_BIN,
            "-nostdin",
            "-y",
            "-framerate",
            fps_str,
            "-i",
            os.path.join(up_frames, "frame_%06d.jpg"),
            "-i",
            in_path,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-vf",
            f"scale={tw}:{th}:flags=lanczos",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "copy",
            "-shortest",
            tmp_out,
        ]
        subprocess.run(
            stitch_cmd,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.replace(tmp_out, out_path)
    finally:
        shutil.rmtree(TEMP_DIR, ignore_errors=True)


def run_colab_t4_batch(files: list[str], resolution: str, model: str) -> None:
    if not check_colab_token_exists():
        raise RuntimeError(
            "Akun Google Colab belum login. Silakan tempel kode login pada popup 'Hubungkan Google Colab T4' di layar."
        )
    session_name = "upscaler-t4"
    STATE.log("[COLAB-T4] Membersihkan sesi Colab sebelumnya (jika ada) & menyewa GPU T4...")
    STATE.set_progress(8, "Menyewa Google Colab GPU T4 (16GB VRAM)...")
    subprocess.run(["colab", "stop", "-s", session_name], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    subprocess.run(["colab", "stop"], stdin=subprocess.DEVNULL, capture_output=True, text=True)

    r_new = subprocess.run(
        ["colab", "new", "-s", session_name, "--gpu", "T4"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    if r_new.returncode != 0:
        raise RuntimeError(
            f"Gagal menyewa Colab GPU T4: {r_new.stderr.strip() or r_new.stdout.strip()}. "
            "Pastikan sudah login Google Colab di dashboard."
        )

    try:
        STATE.log("[COLAB-T4] Menyiapkan direktori & menginstal Real-ESRGAN (Python 3.13 + PyTorch CUDA) di VM T4...")
        STATE.set_progress(15, "Menginstal Real-ESRGAN di Colab GPU T4...")
        setup_code = """
import os, subprocess, sys
try:
    os.makedirs('/content/in_vids', exist_ok=True)
    os.makedirs('/content/out_vids', exist_ok=True)
    if not os.path.exists('/content/Real-ESRGAN/inference_realesrgan_video.py'):
        subprocess.run('git clone --depth 1 -q https://github.com/XPixelGroup/BasicSR.git /content/BasicSR', shell=True, check=True)
        subprocess.run('git clone --depth 1 -q https://github.com/xinntao/Real-ESRGAN.git /content/Real-ESRGAN', shell=True, check=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ffmpeg-python'], check=True)
    with open('/content/BasicSR/basicsr/version.py', 'w', encoding='utf-8') as f:
        f.write('__version__ = "1.4.2"\\n__gitsha__ = "unknown"\\nversion_info = (1, 4, 2)\\n')
    with open('/content/Real-ESRGAN/realesrgan/version.py', 'w', encoding='utf-8') as f:
        f.write('__version__ = "0.3.0"\\n__gitsha__ = "unknown"\\nversion_info = (0, 3, 0)\\n')
    deg_p = '/content/BasicSR/basicsr/data/degradations.py'
    if os.path.exists(deg_p):
        t = open(deg_p, 'r', encoding='utf-8').read()
        nt = t.replace('from torchvision.transforms.functional_tensor import rgb_to_grayscale',
                       'from torchvision.transforms.functional import rgb_to_grayscale')
        if nt != t:
            open(deg_p, 'w', encoding='utf-8').write(nt)
    sys.path.insert(0, '/content/BasicSR')
    sys.path.insert(0, '/content/Real-ESRGAN')
    import torch
    from realesrgan import RealESRGANer
    print('COLAB_SETUP_READY | PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
except Exception as e:
    import traceback
    traceback.print_exc()
    print('COLAB_SETUP_FAILED:', e)
"""
        r_setup = subprocess.run(
            ["colab", "exec", "-s", session_name, "--timeout", "600"],
            input=setup_code,
            capture_output=True,
            text=True,
        )
        setup_out = (r_setup.stdout or "") + "\n" + (r_setup.stderr or "")
        if r_setup.returncode != 0 or "COLAB_SETUP_READY" not in setup_out:
            STATE.log(f"[COLAB-T4] Output setup:\n{setup_out.strip()}")
            raise RuntimeError(f"Setup Real-ESRGAN di Colab gagal: {setup_out.strip()[-300:]}")
        STATE.log("[COLAB-T4] ✅ Real-ESRGAN berhasil terpasang di Colab GPU T4!")

        total = len(files)
        for idx, fpath in enumerate(files, 1):
            if STATE.cancel_requested:
                raise RuntimeError("Dibatalkan oleh pengguna.")
            STATE.current_clip = idx
            fname = os.path.basename(fpath)
            meta = probe_video(fpath)
            tw, th, scale_factor = compute_target_dimensions(meta["width"], meta["height"], resolution)

            STATE.log(f"[COLAB-T4] ({idx}/{total}) Mengunggah {fname} ke Colab VM...")
            STATE.set_progress(
                30,
                f"[{idx}/{total}] Mengunggah {fname} ke Colab T4...",
            )
            remote_in = f"/content/in_vids/{fname}"
            subprocess.run(
                ["colab", "upload", "-s", session_name, fpath, remote_in],
                stdin=subprocess.DEVNULL,
                check=True,
            )

            base = os.path.splitext(fname)[0]
            out_tag = resolution.split(" ")[0].lower().replace("(", "")
            out_fname = f"{base}_{out_tag}_{tw}x{th}_colab_t4.mp4"
            remote_out = f"/content/out_vids/{out_fname}"

            STATE.log(
                f"[COLAB-T4] ({idx}/{total}) Menjalankan Real-ESRGAN ({model}) di Tesla T4 GPU -> {tw}x{th}..."
            )
            STATE.set_progress(
                55,
                f"[{idx}/{total}] Colab Tesla T4 Upscaling: {fname} -> {tw}x{th}...",
            )
            infer_code = f"""
import os, subprocess, sys, time
import cv2
import torch
import torch.nn.functional as F

sys.path.insert(0, '/content/BasicSR')
sys.path.insert(0, '/content/Real-ESRGAN')
from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.utils.download_util import load_file_from_url
from realesrgan.archs.srvgg_arch import SRVGGNetCompact

try:
    t0 = time.time()
    os.makedirs('/content/out_vids', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_fp16 = torch.cuda.is_available()

    model_name = {model!r}
    if model_name == 'RealESRGAN_x4plus':
        net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        url = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'
    elif model_name == 'RealESRGAN_x4plus_anime_6B':
        net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
        url = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth'
    else:
        net = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type='prelu')
        url = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth'

    model_path = load_file_from_url(url=url, model_dir='/content/weights', progress=False, file_name=None)
    loadnet = torch.load(model_path, map_location='cpu')
    keyname = 'params_ema' if 'params_ema' in loadnet else ('params' if 'params' in loadnet else None)
    net.load_state_dict(loadnet[keyname] if keyname else loadnet, strict=True)
    net.eval().to(device)
    if use_fp16:
        net.half()

    cap = cv2.VideoCapture({remote_in!r})
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Check if Tesla T4 hardware encoder h264_nvenc is available
    nvenc_test = subprocess.run(
        ['ffmpeg', '-hide_banner', '-f', 'lavfi', '-i', 'nullsrc=s=256x256:d=0.1', '-c:v', 'h264_nvenc', '-f', 'null', '-'],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    vcodec_args = ['-c:v', 'h264_nvenc', '-preset', 'p4', '-cq', '19'] if nvenc_test.returncode == 0 else ['-c:v', 'libx264', '-preset', 'superfast', '-crf', '18']
    print(f'T4_START_FRAMES: {{total_f}} @ {{fps}}fps | GPU={{torch.cuda.get_device_name(0) if use_fp16 else "CPU"}} | ENCODER={{vcodec_args[1]}}', flush=True)

    ff_cmd = [
        'ffmpeg', '-nostdin', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{tw}x{th}', '-r', str(fps), '-i', 'pipe:0',
        '-i', {remote_in!r},
        '-map', '0:v:0', '-map', '1:a:0?',
        *vcodec_args,
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-c:a', 'copy', '-shortest',
        {remote_out!r}
    ]
    ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    idx_f = 0
    with torch.inference_mode():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            idx_f += 1
            # 100% GPU pipeline: uint8 -> fp16 on GPU -> AI super-res -> GPU bicubic resize -> uint8 on GPU
            img_t = torch.from_numpy(frame).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0)
            img_t = (img_t.half() if use_fp16 else img_t.float()).div_(255.0)
            out_t = net(img_t)
            if out_t.shape[2] != {th} or out_t.shape[3] != {tw}:
                out_t = F.interpolate(out_t, size=({th}, {tw}), mode='bicubic', align_corners=False)
            out_u8 = out_t.squeeze(0).permute(1, 2, 0).clamp_(0, 1).mul_(255.0).byte().cpu().numpy()
            if ff_proc.stdin:
                ff_proc.stdin.write(out_u8.tobytes())
            if idx_f == 1 or idx_f % 15 == 0 or idx_f == total_f:
                print(f'T4_FRAME: {{idx_f}}/{{max(total_f, idx_f)}} ({{time.time()-t0:.1f}}s)', flush=True)
    cap.release()
    if ff_proc.stdin:
        ff_proc.stdin.close()
    ff_ret = ff_proc.wait()
    if ff_ret != 0:
        raise RuntimeError(f'FFmpeg encoder exited with {{ff_ret}}')
    print('CLIP_DONE:', {remote_out!r}, os.path.getsize({remote_out!r}), f'total_gpu_sec={{time.time()-t0:.1f}}s', flush=True)
except Exception as e:
    import traceback
    traceback.print_exc()
    print('CLIP_FAILED:', e, flush=True)
"""
            p_inf = subprocess.Popen(
                ["colab", "exec", "-s", session_name, "--timeout", "600"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            STATE.active_proc = p_inf
            if p_inf.stdin:
                p_inf.stdin.write(infer_code)
                p_inf.stdin.close()
            inf_lines: list[str] = []
            if p_inf.stdout:
                for line in p_inf.stdout:
                    line_s = line.strip()
                    if line_s:
                        inf_lines.append(line_s)
                    if "T4_FRAME:" in line_s:
                        m = re.search(r"T4_FRAME:\s*(\d+)/(\d+)", line_s)
                        if m:
                            cf, tf = int(m.group(1)), max(1, int(m.group(2)))
                            pct = 32 + int((cf / tf) * 52)
                            STATE.set_progress(
                                pct,
                                f"[{idx}/{total}] Colab Tesla T4 GPU: {cf}/{tf} frame ({pct}%) -> {tw}x{th}",
                            )
                            STATE.log(f"[COLAB-T4] Frame {cf}/{tf} selesai di Tesla T4")
                    elif "T4_FFMPEG_MUX_START" in line_s:
                        STATE.set_progress(86, f"[{idx}/{total}] Menggabungkan MP4 4K ({tw}x{th}) di Colab T4...")
                        STATE.log("[COLAB-T4] Menggabungkan frame hasil upscale menjadi MP4 4K...")
            r_code = p_inf.wait()
            STATE.active_proc = None
            inf_out = "\n".join(inf_lines)
            if r_code != 0 or "CLIP_DONE:" not in inf_out:
                STATE.log(f"[COLAB-T4] Detail error inferensi:\n{inf_out.strip()}")
                raise RuntimeError(f"Inferensi Colab gagal pada {fname}: {inf_out.strip()[-350:]}")

            STATE.set_progress(88, f"[{idx}/{total}] Mengunduh {out_fname} dari Colab T4 ke PC...")
            local_out = os.path.join(OUTPUT_DIR, out_fname)
            STATE.log(f"[COLAB-T4] ({idx}/{total}) Mengunduh hasil {out_fname} ke PC lokal...")
            subprocess.run(
                ["colab", "download", "-s", session_name, remote_out, local_out],
                stdin=subprocess.DEVNULL,
                check=True,
            )
            STATE.log(f"[COLAB-T4] ✅ Selesai & tersimpan: {local_out}")
    finally:
        STATE.log(f"[COLAB-T4] Menghentikan sesi Colab GPU ({session_name}) agar tidak menyedot CU...")
        subprocess.run(["colab", "stop", "-s", session_name], capture_output=True, text=True)
        r_sess = subprocess.run(["colab", "sessions"], capture_output=True, text=True)
        STATE.colab_sessions_text = (r_sess.stdout or r_sess.stderr).strip() or "No active sessions"
        STATE.log(f"[COLAB-T4] Status Sesi Colab: {STATE.colab_sessions_text}")


def run_upscale_worker(files: list[str], resolution: str, model: str, engine: str, fps_opt: str = "Original") -> None:
    with STATE.lock:
        STATE.job_status = "running"
        STATE.cancel_requested = False
        STATE.total_clips = len(files)
        STATE.current_clip = 0
        STATE.progress_pct = 5
        STATE.job_title = f"Memulai proses {len(files)} video ({engine})..."

    t_start = time.time()
    try:
        if engine == "colab_t4":
            run_colab_t4_batch(files, resolution, model)
        else:
            total = len(files)
            for idx, fpath in enumerate(files, 1):
                if STATE.cancel_requested:
                    raise RuntimeError("Dibatalkan oleh pengguna.")
                STATE.current_clip = idx
                fname = os.path.basename(fpath)
                base = os.path.splitext(fname)[0]
                meta = probe_video(fpath)
                tw, th, _ = compute_target_dimensions(meta["width"], meta["height"], resolution)
                out_tag = resolution.split(" ")[0].lower().replace("(", "")
                eng_tag = "vulkan" if engine == "local_vulkan" else "ffmpeg"
                out_fname = f"{base}_{out_tag}_{tw}x{th}_{eng_tag}.mp4"
                out_path = os.path.join(OUTPUT_DIR, out_fname)

                if engine == "local_vulkan":
                    upscale_clip_local_vulkan(fpath, out_path, resolution, model, idx, total)
                else:
                    upscale_clip_local_ffmpeg(fpath, out_path, resolution, fps_opt, idx, total)
                STATE.log(f"[DONE] ({idx}/{total}) Hasil tersimpan: {out_fname}")

        elapsed = time.time() - t_start
        STATE.set_progress(100, f"Selesai memproses {len(files)} video dalam {elapsed:.1f} detik!")
        with STATE.lock:
            STATE.job_status = "completed"
        STATE.log(f"🎉 Seluruh antrean ({len(files)} video) selesai dalam {elapsed:.1f} detik!")
    except Exception as exc:
        STATE.log(f"❌ [ERROR] {exc}")
        with STATE.lock:
            STATE.job_status = "error"
            STATE.job_title = f"Terhenti: {exc}"


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return  # Keep terminal clean

    def _send_json(self, data: dict, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _serve_file(self, filepath: str) -> None:
        if not os.path.exists(filepath) or not os.path.isfile(filepath):
            self.send_error(404, "File not found")
            return
        ctype, _ = mimetypes.guess_type(filepath)
        ctype = ctype or "application/octet-stream"
        fsize = os.path.getsize(filepath)

        # Support HTTP Range for smooth HTML5 video scrubbing
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            try:
                byte_range = range_header.split("=")[1].split("-")
                start = int(byte_range[0]) if byte_range[0] else 0
                end = int(byte_range[1]) if len(byte_range) > 1 and byte_range[1] else fsize - 1
                end = min(end, fsize - 1)
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{fsize}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with open(filepath, "rb") as f:
                    f.seek(start)
                    self.wfile.write(f.read(length))
                return
            except Exception:
                pass

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(fsize))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with open(filepath, "rb") as f:
            shutil.copyfileobj(f, self.wfile)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/status":
            with STATE.lock:
                logs_copy = list(STATE.logs[-120:])
                status_data = {
                    "job_status": STATE.job_status,
                    "job_title": STATE.job_title,
                    "progress_pct": STATE.progress_pct,
                    "current_clip": STATE.current_clip,
                    "total_clips": STATE.total_clips,
                    "logs": logs_copy,
                    "local_gpu": STATE.local_gpu_name,
                    "ffmpeg_ready": bool(shutil.which("ffmpeg") or os.path.exists(FFMPEG_BIN)),
                    "vulkan_ready": os.path.exists(VULKAN_EXE),
                    "colab_authenticated": check_colab_token_exists(),
                    "colab_usage": STATE.colab_usage_text,
                    "colab_sessions": STATE.colab_sessions_text,
                    "input_videos": list_videos(INPUT_DIR, "/media/input"),
                    "output_videos": list_videos(OUTPUT_DIR, "/media/output"),
                    "notebook_path": os.path.join(BASE_DIR, "4k_Video_Upscaler_Colab_(Real_ESRGAN).ipynb"),
                }
            self._send_json(status_data)
            return

        if path.startswith("/media/input/"):
            fname = urllib.parse.unquote(path[len("/media/input/") :])
            self._serve_file(os.path.join(INPUT_DIR, os.path.basename(fname)))
            return

        if path.startswith("/media/output/"):
            fname = urllib.parse.unquote(path[len("/media/output/") :])
            self._serve_file(os.path.join(OUTPUT_DIR, os.path.basename(fname)))
            return

        if path == "/download-notebook":
            nb_path = os.path.join(BASE_DIR, "4k_Video_Upscaler_Colab_(Real_ESRGAN).ipynb")
            if os.path.exists(nb_path):
                raw = open(nb_path, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ipynb+json")
                self.send_header(
                    "Content-Disposition",
                    'attachment; filename="4k_Video_Upscaler_Colab_(Real_ESRGAN).ipynb"',
                )
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

        if path in ("/", "/index.html"):
            self._serve_file(os.path.join(STATIC_DIR, "index.html"))
            return

        candidate = os.path.join(STATIC_DIR, os.path.basename(path))
        if os.path.exists(candidate):
            self._serve_file(candidate)
            return
        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", "0") or "0")

        if path == "/api/upload":
            raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "clip.mp4"))
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(raw_name))
            if not safe_name.lower().endswith((".mp4", ".mov", ".mkv", ".webm")):
                safe_name += ".mp4"
            dst = os.path.join(INPUT_DIR, safe_name)
            remaining = length
            with open(dst, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 256 * 1024))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            STATE.log(f"[UPLOAD] Video ditambahkan ke antrean: {safe_name} ({length / (1024*1024):.2f} MB)")
            self._send_json({"ok": True, "filename": safe_name})
            return

        body_bytes = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(body_bytes.decode("utf-8") or "{}")
        except Exception:
            payload = {}

        if path == "/api/create-demo":
            demo_name = "demo_clip_5s_360p.mp4"
            demo_path = os.path.join(INPUT_DIR, demo_name)
            STATE.log("[DEMO] Membuat klip video sampel 5 detik (640x360 @ 24fps, 120 frame) dengan FFmpeg...")
            subprocess.run(
                [
                    FFMPEG_BIN,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=640x360:rate=24:duration=5",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=5",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    demo_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            STATE.log(f"[DEMO] Klip sampel siap: {demo_name}")
            self._send_json({"ok": True, "filename": demo_name})
            return

        if path == "/api/delete-input":
            fname = os.path.basename(payload.get("filename", ""))
            target = os.path.join(INPUT_DIR, fname)
            if fname and os.path.exists(target):
                os.remove(target)
                STATE.log(f"[DELETE] Input dihapus: {fname}")
            self._send_json({"ok": True})
            return

        if path == "/api/delete-output":
            fname = os.path.basename(payload.get("filename", ""))
            target = os.path.join(OUTPUT_DIR, fname)
            if fname and os.path.exists(target):
                os.remove(target)
                STATE.log(f"[DELETE] Output dihapus: {fname}")
            self._send_json({"ok": True})
            return

        if path == "/api/install-vulkan":
            threading.Thread(target=ensure_vulkan_installed, daemon=True).start()
            self._send_json({"ok": True})
            return

        if path in ("/api/colab-login", "/api/colab-auth-url"):
            try:
                from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI
                from google_auth_oauthlib.flow import InstalledAppFlow

                cfg_res = resources.files("colab_cli").joinpath("oauth_config.json")
                client_cfg = json.loads(cfg_res.read_text())
                flow = InstalledAppFlow.from_client_config(client_cfg, PUBLIC_SCOPES)
                flow.redirect_uri = REMOTE_REDIRECT_URI
                auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
                STATE.pending_oauth_flow = flow
                STATE.pending_oauth_url = auth_url
                STATE.log("[COLAB-AUTH] Link OAuth Google Colab dibuat. Silakan buka link & tempel kode otorisasi di popup dashboard.")
                self._send_json({"ok": True, "auth_url": auth_url})
            except Exception as e:
                STATE.log(f"[COLAB-AUTH] ❌ Gagal membuat link OAuth: {e}")
                self._send_json({"ok": False, "error": str(e)}, 500)
            return

        if path == "/api/colab-auth-code":
            code = str(payload.get("code", "")).strip()
            if not code:
                self._send_json({"ok": False, "error": "Kode otorisasi tidak boleh kosong."}, 400)
                return
            if not STATE.pending_oauth_flow:
                self._send_json({"ok": False, "error": "Sesi link OAuth belum dibuat. Klik '1. Buka Halaman Login Google' terlebih dahulu."}, 400)
                return
            try:
                from colab_cli.auth import _save_token_to_keyring

                STATE.pending_oauth_flow.fetch_token(code=code)
                creds = STATE.pending_oauth_flow.credentials
                _save_token_to_keyring(creds.to_json())
                STATE.pending_oauth_flow = None
                STATE.log("[COLAB-AUTH] ✅ Login Google Colab berhasil! Token OAuth tersimpan di Windows Keyring.")
                r_u = subprocess.run(["colab", "usage"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                STATE.colab_usage_text = (r_u.stdout or r_u.stderr).strip() or "Terhubung"
                r_s = subprocess.run(["colab", "sessions"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                STATE.colab_sessions_text = (r_s.stdout or r_s.stderr).strip() or "No active sessions"
                self._send_json({"ok": True})
            except Exception as e:
                STATE.log(f"[COLAB-AUTH] ❌ Kode otorisasi ditolak: {e}")
                self._send_json({"ok": False, "error": f"Gagal memverifikasi kode: {e}"}, 400)
            return

        if path == "/api/colab-check":
            def _check_worker() -> None:
                STATE.log("[COLAB] Memeriksa saldo Compute Units (colab usage) & sesi aktif (colab sessions)...")
                r_u = subprocess.run(["colab", "usage"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                STATE.colab_usage_text = (r_u.stdout or r_u.stderr).strip() or "Tidak ada output"
                r_s = subprocess.run(["colab", "sessions"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                STATE.colab_sessions_text = (r_s.stdout or r_s.stderr).strip() or "No active sessions"
                STATE.log(f"[COLAB] Sesi aktif: {STATE.colab_sessions_text}")

            threading.Thread(target=_check_worker, daemon=True).start()
            self._send_json({"ok": True})
            return

        if path == "/api/colab-stop":
            def _stop_worker() -> None:
                STATE.log("[COLAB] Menghentikan semua sesi GPU Colab aktif (colab stop)...")
                subprocess.run(["colab", "stop"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                r_s = subprocess.run(["colab", "sessions"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                STATE.colab_sessions_text = (r_s.stdout or r_s.stderr).strip() or "No active sessions"
                STATE.log(f"[COLAB] Status setelah stop: {STATE.colab_sessions_text}")

            threading.Thread(target=_stop_worker, daemon=True).start()
            self._send_json({"ok": True})
            return

        if path == "/api/stop-job":
            STATE.cancel_requested = True
            if STATE.active_proc:
                try:
                    STATE.active_proc.terminate()
                except Exception:
                    pass
            STATE.log("[STOP] Permintaan penghentian proses dikirim.")
            self._send_json({"ok": True})
            return

        if path == "/api/upscale":
            with STATE.lock:
                if STATE.job_status == "running":
                    self._send_json({"ok": False, "error": "Masih ada proses upscale yang sedang berjalan."}, 400)
                    return

            resolution = payload.get("resolution", "FHD (1920 x 1080)")
            model = payload.get("model", "RealESRGAN_x4plus")
            engine = payload.get("engine", "local_ffmpeg")
            fps_opt = str(payload.get("fps", "Original"))
            selected = payload.get("files", [])

            if selected:
                files = [
                    os.path.join(INPUT_DIR, os.path.basename(f))
                    for f in selected
                    if os.path.exists(os.path.join(INPUT_DIR, os.path.basename(f)))
                ]
            else:
                files = [os.path.join(INPUT_DIR, v["name"]) for v in list_videos(INPUT_DIR, "/media/input")]

            if not files:
                self._send_json(
                    {
                        "ok": False,
                        "error": "Belum ada video di antrean input. Upload video atau klik 'Buat Klip Demo 5 Detik' terlebih dahulu.",
                    },
                    400,
                )
                return

            threading.Thread(
                target=run_upscale_worker,
                args=(files, resolution, model, engine, fps_opt),
                daemon=True,
            ).start()
            self._send_json({"ok": True, "count": len(files)})
            return

        self.send_error(404, "Unknown endpoint")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), DashboardHandler)
    url = f"http://localhost:{PORT}"
    print(f"=== 4K Video Upscaler Local Dashboard running at {url} ===", flush=True)
    if "--auto-run-colab" in sys.argv:
        in_vids = [os.path.join(INPUT_DIR, v["name"]) for v in list_videos(INPUT_DIR, "/media/input")]
        if in_vids:
            threading.Thread(
                target=run_upscale_worker,
                args=([in_vids[0]], "4k (3840 x 2160)", "realesr-animevideov3", "colab_t4", "Original"),
                daemon=True,
            ).start()
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
        server.server_close()


if __name__ == "__main__":
    main()
