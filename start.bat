@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

cd /d "%~dp0"

echo ============================================================
echo   DonghuaThai Studio - Local Web App Launcher (Windows)
echo ============================================================
echo.

REM 1. Check FFmpeg
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [WARNING] ไม่พบ ffmpeg ใน PATH!
    echo           กรุณาติดตั้งด้วยคำสั่ง: winget install Gyan.FFmpeg
    echo           หรือระบุ FFMPEG_PATH ในไฟล์ .env
    echo.
)

REM 2. Copy .env if missing
if not exist ".env" (
    if exist ".env.example" (
        copy /Y ".env.example" ".env" >nul
        echo [INFO] สร้างไฟล์ .env จาก .env.example แล้ว
    )
)

REM 3. Create .venv if missing (prefer uv with Python 3.12 for prebuilt faster-whisper wheels)
if not exist ".venv\Scripts\python.exe" (
    echo [INFO] กำลังสร้าง Virtual Environment (.venv)...
    where uv >nul 2>&1
    if not errorlevel 1 (
        echo [INFO] พบ uv กำลังสร้าง venv ด้วย Python 3.12...
        uv venv --python 3.12 .venv
        if errorlevel 1 (
            echo [WARN] สร้างด้วย Python 3.12 ไม่สำเร็จ ลองใช้ Python ที่มีในเครื่อง...
            uv venv .venv
        )
    ) else (
        python -m venv .venv
        if errorlevel 1 (
            echo [ERROR] ไม่พบ Python 3.10+ กรุณาติดตั้ง Python หรือ uv ก่อนครับ
            pause
            exit /b 1
        )
    )
)

REM 4. Install dependencies if uvicorn is not yet installed
if not exist ".venv\Scripts\uvicorn.exe" (
    echo [INFO] กำลังติดตั้ง dependencies จาก requirements.txt (ครั้งแรกอาจใช้เวลาสักครู่)...
    where uv >nul 2>&1
    if not errorlevel 1 (
        uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
    ) else (
        ".venv\Scripts\python.exe" -m pip install --upgrade pip
        ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    )
    if errorlevel 1 (
        echo [ERROR] ติดตั้ง dependencies ไม่สำเร็จ กรุณาตรวจสอบข้อความด้านบน
        pause
        exit /b 1
    )
)

echo.
echo [INFO] กำลังเปิดเซิร์ฟเวอร์ DonghuaThai Studio ที่ http://0.0.0.0:8000 ...
echo [INFO] เปิดเบราว์เซอร์ไปที่ http://127.0.0.1:8000 (หรือ IP ในวง LAN)
echo [INFO] กด Ctrl+C เพื่อปิดเซิร์ฟเวอร์
echo.

".venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000

pause
