param(
    [string]$SessionName = "esrgan-t4",
    [string]$GpuType = "T4"
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$InputDir   = Join-Path $ProjectDir "input_videos"
$OutputDir  = Join-Path $ProjectDir "output_videos"
$WorkerPy   = Join-Path $ProjectDir "colab_esrgan_worker.py"

New-Item -ItemType Directory -Force -Path $InputDir  | Out-Null
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$Videos = Get-ChildItem -Path $InputDir -Include *.mp4,*.mov,*.mkv,*.webm -File -Recurse
if ($Videos.Count -eq 0) {
    Write-Host "[INFO] Folder input_videos masih kosong. Menjalankan benchmark klip demo 5 detik (120 frame) di Colab GPU $GpuType (auto-stop)..." -ForegroundColor Cyan
    colab run --gpu $GpuType $WorkerPy
    colab sessions
    exit 0
}

Write-Host "=== [1/5] Menyewa Colab GPU $GpuType (Session: $SessionName) ===" -ForegroundColor Cyan
colab new -s $SessionName --gpu $GpuType

try {
    Write-Host "=== [2/5] Mengunggah $($Videos.Count) klip video ke Colab ===" -ForegroundColor Cyan
    "import os; os.makedirs('/content/input_videos', exist_ok=True); os.makedirs('/content/output_videos', exist_ok=True)" | colab exec -s $SessionName
    foreach ($v in $Videos) {
        Write-Host " -> Uploading $($v.Name)..."
        colab upload -s $SessionName $v.FullName "/content/input_videos/$($v.Name)"
    }

    Write-Host "=== [3/5] Menjalankan Real-ESRGAN Video Upscaling di GPU $GpuType ===" -ForegroundColor Cyan
    colab exec -s $SessionName -f $WorkerPy

    Write-Host "=== [4/5] Mengunduh hasil video ke $OutputDir ===" -ForegroundColor Cyan
    foreach ($v in $Videos) {
        $Base = [System.IO.Path]::GetFileNameWithoutExtension($v.Name)
        $RemoteOut = "/content/output_videos/${Base}_esrgan_2x.mp4"
        $LocalOut  = Join-Path $OutputDir "${Base}_esrgan_2x.mp4"
        Write-Host " -> Downloading ${Base}_esrgan_2x.mp4..."
        colab download -s $SessionName $RemoteOut $LocalOut
    }
}
finally {
    Write-Host "=== [5/5] Menghentikan sesi Colab GPU & memastikan tidak ada sesi aktif ===" -ForegroundColor Yellow
    colab stop -s $SessionName
    colab sessions
}
