@echo off
chcp 65001 > nul
title O Grinch Vigia de Natal - Monitoramento IA
cls

echo ======================================================================
echo           🎄 O GRINCH VIGIA DE NATAL - INICIANDO SISTEMA 🎅
echo ======================================================================
echo.

cd /d "%~dp0"

set "PYTHON_EXE=C:\Users\User\AppData\Local\Python\bin\python.exe"
if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=python"
)

echo [1/2] Abrindo a interface 3D do Grinch no navegador...
start "" "http://localhost:8000"

echo [2/2] Iniciando o motor de Visao Computacional e IA...
echo (Dica: Pressione ESPACO na janela do video para tirar foto manual ou Q para sair)
echo.

"%PYTHON_EXE%" vigia_grinch.py %*

echo.
echo Sistema encerrado.
pause
