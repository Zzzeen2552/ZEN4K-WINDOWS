@echo off
title 4K Video Upscaler Local Dashboard (Real-ESRGAN)
echo Starting 4K Video Upscaler Local Dashboard on http://localhost:8765 ...
python "%~dp0dashboard_server.py"
pause
