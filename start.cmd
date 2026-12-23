@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
set "PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple"
set "PIP_EXTRA_INDEX_URL="
set "PIP_FIND_LINKS="
"%PY%" -m pip config --site set global.index-url "%PIP_INDEX_URL%" || goto fail
set "GPU_PACKAGES=torch==2.7.1+cu128 torchvision==0.22.1+cu128"
"%PY%" -c "from importlib.metadata import version; import sys; sys.exit((version('torch'),version('torchvision')) != ('2.7.1+cu128','0.22.1+cu128'))" 2>nul && goto dependencies
if exist "wheels\torch-2.7.1+cu128-cp311-cp311-win_amd64.whl" if exist "wheels\torchvision-0.22.1+cu128-cp311-cp311-win_amd64.whl" goto install_gpu
if /i "%~1"=="--official-gpu" goto download_gpu
echo TUNA PyPI does not list the required CUDA 12.8 builds.
echo Only torch and torchvision need the official PyTorch CUDA index.
choice /C YN /M "Download those two wheels from download.pytorch.org"
if errorlevel 2 goto gpu_fail
if not errorlevel 1 goto gpu_fail
:download_gpu
"%PY%" -m pip download --disable-pip-version-check --no-deps --only-binary=:all: --dest wheels --index-url https://download.pytorch.org/whl/cu128 %GPU_PACKAGES% || goto gpu_fail
:install_gpu
"%PY%" -m pip install --find-links wheels %GPU_PACKAGES% || goto gpu_fail
:dependencies
"%PY%" -m pip install -r requirements.txt || goto fail
"%PY%" -m pip check || goto fail
"%PY%" -c "import torch, torchvision; print('PyTorch',torch.__version__,'CUDA',torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0)); print('GPU check:',torch.ones(1,device='cuda').item())" || goto fail
"%PY%" -m pip freeze > installed.txt
if not exist data.yaml (
    "%PY%" prepare.py || goto fail
)
"%PY%" run.py smoke --batch 4 || goto fail
echo Training completed. Check runs\smoke* for results.
pause
exit /b 0
:gpu_fail
echo For local GPU installation, place both files listed in wheels\README.txt in wheels.
:fail
echo Setup or training failed. See the error above.
pause
exit /b 1
