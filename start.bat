@echo off
title FQ-Chat (FastQwen 35B-A3B)
cd /d "%~dp0"

set "PORT=8080"
set "URL=http://127.0.0.1:%PORT%/"
set "EXE=target\release\fastqwen.exe"

if not exist "%EXE%" (
    echo [ERROR] Missing %EXE%
    echo Run: cargo build --release
    pause
    exit /b 1
)

powershell -NoProfile -Command "try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', %PORT%); $c.Close(); exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
    echo FQ-Chat is already running on %URL% - opening browser...
    start "" "%URL%"
    timeout /t 2 >nul
    exit /b 0
)

echo.
echo  FQ-Chat - FastQwen 4 35B-A3B (64K QSA+GDN, Native MTP, 0 B SSD writes)
echo  Loading model into RAM + VRAM (~20 sec)...
echo  Browser will open automatically when ready (LAN phone URL printed below).
echo.

start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 180; $i++) { try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', %PORT%); $c.Close(); Start-Process '%URL%'; break } catch { Start-Sleep -Milliseconds 500 } }"

"%EXE%" serve --port %PORT% --ctx 65536 --think --mtp --draft-k 1

if errorlevel 1 (
    echo.
    echo [ERROR] Server exited with an error.
    pause
)
