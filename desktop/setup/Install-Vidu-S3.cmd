@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Install-Vidu-S3.ps1"
if errorlevel 1 (
  echo.
  echo Setup did not finish. Run this file again to resume.
  pause
  exit /b 1
)
