@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto :run
echo Сначала запустите install.bat
pause
exit /b 1
:run
echo Запускаю презентацию. Это окно не закрывайте, пока она идёт.
".venv\Scripts\python.exe" flow_presentation.py %*
if errorlevel 1 pause
