@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
if errorlevel 1 (
    echo.
    echo [WEIGHT.LAB] Launch stopped with an error. See the message above.
    pause
)
endlocal
