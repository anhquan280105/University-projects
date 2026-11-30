@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto fail
if not exist "model_bundle\manifest.json" (
  echo Extract the model bundle first.
  goto fail
)
".venv\Scripts\python.exe" -m pip install pyinstaller || goto fail
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --onedir --windowed --name NMT_Studio --icon "nmt_studio\assets\nmt_studio.ico" --add-data "nmt_studio\assets;nmt_studio\assets" --add-data "nmt_studio\evaluation;nmt_studio\evaluation" --add-data "nmt_studio\specs.json;nmt_studio" --collect-all sacremoses --hidden-import nmt_studio.engine --hidden-import torch.nn.utils.rnn run_app.py || goto fail
xcopy /E /I /Y "model_bundle" "dist\NMT_Studio\model_bundle" >nul || goto fail
echo Build complete: dist\NMT_Studio\NMT_Studio.exe
echo Keep the entire dist\NMT_Studio folder. Test offline before distribution.
pause
exit /b 0
:fail
echo Build failed. Run setup and check the bundle and error output.
pause
exit /b 1
