@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo ============================================================
echo  Установка UJIApp: окружение .venv и пакеты
echo ============================================================
echo.

rem --- Ищем Python 3.12: сначала через py, потом python ---
set "PY="
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY=py -3.12"
if defined PY goto :have_python
python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=python"
if defined PY goto :have_python
echo Не найден Python 3.12.
echo Установите его с python.org: Windows installer 64-bit,
echo галочка "Add python.exe to PATH" внизу первого окна установщика.
goto :fail

:have_python
echo Python: %PY%
%PY% -c "import tkinter" >nul 2>&1
if errorlevel 1 (
  echo В Python нет tkinter. Переустановите Python с компонентом "tcl/tk and IDLE".
  goto :fail
)

if exist ".venv\Scripts\python.exe" goto :have_venv
echo Создаю окружение .venv ...
%PY% -m venv .venv
if errorlevel 1 goto :fail
:have_venv
set "VPY=.venv\Scripts\python.exe"

if exist "wheels\" goto :offline
echo Папки wheels нет: скачиваю пакеты из интернета, около 250 МБ ...
"%VPY%" -m pip install -r requirements-run.txt
if errorlevel 1 goto :fail
goto :check

:offline
echo Ставлю пакеты из папки wheels, интернет не нужен ...
"%VPY%" -m pip install --no-index --find-links wheels -r requirements-run.txt
if errorlevel 1 goto :fail

:check
echo.
echo Проверяю, что всё импортируется ...
"%VPY%" -c "import numpy, pandas, matplotlib, tkinter, torch; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| matplotlib', matplotlib.__version__, '| torch', torch.__version__)"
if errorlevel 1 (
  echo Если ошибка про DLL при импорте torch: установите vc_redist.x64.exe
  echo от Microsoft и запустите install.bat ещё раз.
  goto :fail
)

echo.
if not exist "data\trainingData.csv" echo ВНИМАНИЕ: нет файла data\trainingData.csv
if not exist "data\ValidationData.csv" echo ВНИМАНИЕ: нет файла data\ValidationData.csv
echo.
echo Готово. Запуск программы: run_ujiapp.bat, презентации: run_presentation.bat
echo.
pause
exit /b 0

:fail
echo.
echo ОШИБКА: установка не закончена. Сообщения выше подскажут причину.
echo.
pause
exit /b 1
