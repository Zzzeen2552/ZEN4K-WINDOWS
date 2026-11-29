# 🎬 ZEN4K WINDOWS — 4K Video Upscaler Studio (Local GPU & Google Colab T4)

**ZEN4K WINDOWS** adalah studio & web dashboard lokal untuk Windows yang dirancang untuk meng-upscale video (khususnya format **Vertical 9:16** maupun Landscape 16:9) hingga resolusi **1080p (FHD)** dan **4K (2160×3840 / 3840×2160)** menggunakan **3 pilihan engine**:

1. **⚡ Local Fast (`FFmpeg Lanczos + Contrast Adaptive Unsharp`)**:
   - Upscale instan dalam hitungan detik di PC lokal dengan tekstur fotografi alami 100% (cocok untuk kebutuhan Microstock seperti Adobe Stock / Shutterstock).
2. **🎮 Local GPU AI (`Real-ESRGAN NCNN Vulkan`)**:
   - Menjalankan AI Super-Resolution (`realesr-animevideov3` / `RealESRGAN_x4plus`) langsung di GPU lokal dengan *smart tiling* (`Tile=256/192`), aman bahkan untuk GPU dengan VRAM 2 GB (seperti NVIDIA GeForce GTX 1050).
   - Otomatis mengunduh binary portable `realesrgan-ncnn-vulkan` (~40 MB) saat pertama kali digunakan.
3. **☁️ Google Colab Cloud GPU T4 (`16GB VRAM via google-colab-cli`)**:
   - Terintegrasi dengan `google-colab-cli` (`colab`) untuk menyewa GPU **NVIDIA Tesla T4 (16 GB VRAM)** di Google Colab secara otomatis dari dashboard lokal.
   - Menggunakan **Pure-GPU Tensor Resize (`torch.nn.functional.interpolate` FP16)** + **Direct Hardware Encoder Pipe (`h264_nvenc`)** serta otomatis menjalankan `colab stop` setelah selesai agar tidak menguras saldo Compute Units (CU).

---

## ✨ Fitur Utama
- **Full-Height Vertical (9:16) Studio UI**: Kanvas pratinjau setinggi layar penuh (`100vh`) dengan mode **Split Compare** rapat (*side-by-side* tersinkronisasi saat *Play/Pause/Seek*).
- **Deteksi & Peringatan Track Audio Otomatis (`🔊 AUDIO DETECTED`)**: Memberikan peringatan kuning otomatis jika video (seperti *Time-Lapse* / *Stock Footage*) masih memiliki track audio.
- **In-Dashboard Google Colab OAuth Login**: Hubungkan akun Google Colab langsung melalui popup di dalam dashboard.
- **Pilihan Engine, Resolusi & Frame Rate**:
  - **Engine Preset**: `Standard` (`Proteus / realesr-animevideov3`) & `Precise` (`Artemis / RealESRGAN_x4plus`)
  - **Output Resolution**: `1080p` & `4K` (otomatis mendeteksi orientasi Portrait 9:16 atau Landscape 16:9)
  - **Output Frame Rate**: `Original`, `30`, `60`, `90`, `120` fps

---

## 🚀 Cara Menjalankan di Windows

### 1. Prasyarat
- **Python 3.10+**
- **FFmpeg** (pastikan `ffmpeg` & `ffprobe` tersedia di PATH atau terinstal melalui `winget install Gyan.FFmpeg`)
- *(Opsional untuk mode Cloud GPU)*:
  ```powershell
  pip install google-colab-cli
  ```

### 2. Menyalakan Studio Dashboard
Klik ganda file **`Start_Dashboard.bat`** atau jalankan lewat PowerShell:
```powershell
python dashboard_server.py
```
Lalu buka di browser:
👉 **http://localhost:8765**

---

## 📂 Struktur Proyek
- `dashboard_server.py` — Server HTTP lokal (`http://localhost:8765`) & orkestrator FFmpeg, Real-ESRGAN Vulkan, dan Google Colab T4.
- `static/index.html` — Antarmuka Web Studio ZEN4K WINDOWS.
- `Start_Dashboard.bat` — Shortcut 1-klik untuk menyalakan server di Windows.
- `4k_Video_Upscaler_Colab_(Real_ESRGAN).ipynb` & `ESRGAN_4_Video.ipynb` — Notebook Google Colab mandiri (sudah dilengkapi auto-patch kompatibilitas PyTorch 2.x / Python 3.12+).
- `colab_esrgan_worker.py` & `execute_esrgan_colab.py` — Skrip CLI untuk menjalankan batch upscale via terminal.
