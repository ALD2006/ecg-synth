@echo off
REM ============================================================
REM  ECG-Synth - lanceur de l'interface
REM  Utilise explicitement le Python qui contient torch/streamlit
REM  (evite le conflit avec le streamlit d'Anaconda sur le PATH).
REM ============================================================
cd /d "%~dp0"

set PY=C:\Python314\python.exe
if not exist "%PY%" set PY=python

echo Demarrage de l'interface ECG-Synth...
"%PY%" -m streamlit run app\main.py

pause
