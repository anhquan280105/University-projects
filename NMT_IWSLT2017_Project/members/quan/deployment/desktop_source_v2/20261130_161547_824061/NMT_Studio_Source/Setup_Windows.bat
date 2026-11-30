@echo off
setlocal
cd /d "%~dp0"
echo NMT Studio v2 - Windows setup
if exist ".venv\Scripts\python.exe" goto check_venv
set "PY_CMD="
for %%V in (3 3.14 3.13 3.12) do (
    if not defined PY_CMD (
        py -%%V -c "import sys,struct; assert sys.version_info.major == 3 and sys.version_info >= (3,12) and struct.calcsize('P') == 8" >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD (
    python -c "import sys,struct; assert sys.version_info.major == 3 and sys.version_info >= (3,12) and struct.calcsize('P') == 8" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD goto python_error
%PY_CMD% -m venv .venv || goto fail
:check_venv
".venv\Scripts\python.exe" -c "import sys,struct; assert sys.version_info.major == 3 and sys.version_info >= (3,12) and struct.calcsize('P') == 8" || goto venv_error
".venv\Scripts\python.exe" --version
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto fail
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
".venv\Scripts\python.exe" -m pip check || goto fail
".venv\Scripts\python.exe" -c "import torch,PySide6,sacremoses; print('Runtime imports OK')" || goto fail
echo SETUP SUCCESSFUL
pause
exit /b 0
:python_error
echo Python 3.12 or newer, 64-bit, is required.
pause
exit /b 1
:venv_error
echo Existing .venv is incompatible. Rename it and rerun setup.
pause
exit /b 1
:fail
echo Setup failed. Check network, disk space and wheel compatibility.
echo If the newest Python is not supported by dependencies, use Python 3.12 or 3.13.
pause
exit /b 1
