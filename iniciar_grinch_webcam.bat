@echo off
chcp 65001 > nul
title O Grinch Vigia de Natal (Modo Webcam)
cls

echo ======================================================================
echo       🎄 O GRINCH VIGIA DE NATAL - MODO TESTE WEBCAM 🎅
echo ======================================================================
echo.

cd /d "%~dp0"

set "PYTHON_EXE=C:\Users\User\AppData\Local\Python\bin\python.exe"
if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=python"
)

echo [1/2] Abrindo a interface 3D do Grinch no navegador...
start "" "http://localhost:8000"

echo [2/2] Iniciando com WEBCAM local (indice 0)...
echo.

"%PYTHON_EXE%" vigia_grinch.py --webcam

echo.
echo Sistema encerrado.
pause
