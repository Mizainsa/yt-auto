@echo off
chcp 65001 >nul
set PYTHONUTF8=1
copy /Y "%~dp0poster.py" "%USERPROFILE%\tiktok-poster\poster.py" >nul
"%USERPROFILE%\tiktok-poster\venv\Scripts\python.exe" "%USERPROFILE%\tiktok-poster\poster.py" test > "%~dp0test-log.txt" 2>&1
type "%~dp0test-log.txt"
echo.
echo Finished. This window can be closed.
pause >nul
