"""End-to-end launcher: authenticates Colab CLI (if needed) and runs Real-ESRGAN on Colab T4 GPU."""

import glob
import json
import os
import subprocess
import sys
from importlib import resources

from colab_cli.auth import PUBLIC_SCOPES, _get_token_from_keyring, _save_token_to_keyring
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(PROJECT_DIR, "input_videos")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output_videos")
WORKER_PY = os.path.join(PROJECT_DIR, "colab_esrgan_worker.py")
SESSION_NAME = "esrgan-t4"


def ensure_authenticated() -> None:
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    token_json = _get_token_from_keyring()
    creds = None
    if token_json:
        try:
            creds = Credentials.from_authorized_user_info(json.loads(token_json), PUBLIC_SCOPES)
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
                _save_token_to_keyring(creds.to_json())
        except Exception:
            creds = None

    if not creds or not creds.valid:
        print("[AUTH] Token OAuth belum ditemukan. Membuka browser untuk login otomatis...", flush=True)
        config_resource = resources.files("colab_cli").joinpath("oauth_config.json")
        client_config = json.loads(config_resource.read_text())
        flow = InstalledAppFlow.from_client_config(client_config, PUBLIC_SCOPES)
        creds = flow.run_local_server(port=0, open_browser=True, prompt="consent")
        _save_token_to_keyring(creds.to_json())
        print("[AUTH] Login berhasil & token tersimpan di Windows Keyring!", flush=True)
    else:
        print("[AUTH] Token OAuth Google Colab sudah aktif di Windows Keyring.", flush=True)


def find_local_videos() -> list[str]:
    exts = ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.mkv", "*.MKV", "*.webm")
    files: list[str] = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(INPUT_DIR, ext)))
    return sorted(set(files))


def main() -> None:
    ensure_authenticated()

    print("\n--- [1] Cek Status & Usage Colab ---", flush=True)
    subprocess.run(["colab", "usage"], check=False)

    videos = find_local_videos()
    if not videos:
        print(
            "\n--- [2] Menjalankan Real-ESRGAN di Colab GPU T4 (Benchmark Klip 5 Detik / 120 Frame, Auto-Stop) ---",
            flush=True,
        )
        ret = subprocess.run(["colab", "run", "--gpu", "T4", WORKER_PY], check=False)
        print("\n--- [3] Verifikasi Sesi Aktif (Wajib Bersih) ---", flush=True)
        subprocess.run(["colab", "sessions"], check=False)
        sys.exit(ret.returncode)

    print(f"\n--- [2] Menyewa Colab GPU T4 untuk {len(videos)} video ({SESSION_NAME}) ---", flush=True)
    subprocess.run(["colab", "new", "-s", SESSION_NAME, "--gpu", "T4"], check=True)
    try:
        subprocess.run(
            ["colab", "exec", "-s", SESSION_NAME],
            input="import os; os.makedirs('/content/input_videos', exist_ok=True); os.makedirs('/content/output_videos', exist_ok=True)",
            text=True,
            check=True,
        )
        for v in videos:
            vname = os.path.basename(v)
            print(f" -> Uploading {vname}...", flush=True)
            subprocess.run(
                ["colab", "upload", "-s", SESSION_NAME, v, f"/content/input_videos/{vname}"],
                check=True,
            )

        print("\n--- [3] Menjalankan Real-ESRGAN Upscaling di GPU T4 ---", flush=True)
        subprocess.run(["colab", "exec", "-s", SESSION_NAME, "-f", WORKER_PY], check=True)

        print(f"\n--- [4] Mengunduh Hasil ke {OUTPUT_DIR} ---", flush=True)
        for v in videos:
            base = os.path.splitext(os.path.basename(v))[0]
            out_name = f"{base}_esrgan_2x.mp4"
            subprocess.run(
                [
                    "colab",
                    "download",
                    "-s",
                    SESSION_NAME,
                    f"/content/output_videos/{out_name}",
                    os.path.join(OUTPUT_DIR, out_name),
                ],
                check=False,
            )
    finally:
        print("\n--- [5] Menghentikan Sesi GPU T4 & Verifikasi Sesi ---", flush=True)
        subprocess.run(["colab", "stop", "-s", SESSION_NAME], check=False)
        subprocess.run(["colab", "sessions"], check=False)


if __name__ == "__main__":
    main()
