@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" gui.py
if errorlevel 1 (
  echo.
  echo No se pudo iniciar NBA Predictor. Comprueba Python y el entorno .venv.
  pause
)
