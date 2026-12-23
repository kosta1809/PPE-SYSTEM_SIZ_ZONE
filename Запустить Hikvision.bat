@echo off
cd /d "%~dp0"
chcp 65001 >nul
".venv\Scripts\python.exe" -X utf8 demo.py hik %* 2>gui.log
if errorlevel 1 pause

