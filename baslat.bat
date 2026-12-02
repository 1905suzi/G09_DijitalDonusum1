@echo off
title Dijital Donusum Haritasi
cd /d "%~dp0"

set "PYEXE=python"
where python >nul 2>nul
if errorlevel 1 set "PYEXE=py"

%PYEXE% -c "import socket; s = socket.create_connection(('localhost', 8501), 0.5); s.close()" 2>nul
if %errorlevel%==0 goto OPEN_BROWSER

echo Dijital Donusum Haritasi baslatiliyor...
echo Tarayici birkac saniye icinde otomatik acilacaktir.
echo Uygulamayi kapatmak icin bu siyah pencereyi kapatabilirsiniz.
echo.
%PYEXE% -m streamlit run app.py --server.port 8501 --server.headless false
if errorlevel 1 pause
exit /b 0

:OPEN_BROWSER
start "" "http://localhost:8501"
exit /b 0
