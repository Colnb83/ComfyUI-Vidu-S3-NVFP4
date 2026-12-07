@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PY="
if not exist "..\..\main.py" goto missing
for %%I in ("..\..\.venv\Scripts\python.exe" "..\..\venv\Scripts\python.exe" "..\..\..\python_embeded\python.exe" "..\..\..\python_embedded\python.exe") do if not defined PY if exist "%%~fI" set "PY=%%~fI"
if not defined PY goto missing
echo Vidu S3 ^| ComfyUI
echo 将使用 "%PY%"
"%PY%" -s -c "import torch,sys;print('Python',sys.version.split()[0],'| PyTorch',torch.__version__,'| CUDA',torch.version.cuda);sys.exit(0 if torch.version.cuda else 1)"
if errorlevel 1 goto invalid
"%PY%" -s -m pip --version
if errorlevel 1 goto invalid
if /i "%~1"=="--check" goto checked
echo 请先关闭 ComfyUI。此操作会联网并在上述环境安装 requirements.txt 所列依赖。
choice /C YN /N /M "确认安装请按 Y，退出请按 N。"
if errorlevel 2 goto cancelled
if not errorlevel 1 goto cancelled
"%PY%" -s -m pip install --disable-pip-version-check -r "%~dp0requirements.txt"
if errorlevel 1 goto invalid
echo 依赖安装成功。请重新启动 ComfyUI，使用示例工作流 06 检查模型。
pause
:checked
popd
exit /b 0
:missing
echo 未找到 ComfyUI 的 Python。请将整个节点文件夹放入 custom_nodes，再按 README.md 的说明操作。
goto fail
:invalid
echo 请检查上方信息，确认宿主具有 CUDA 版 PyTorch、pip 及网络连接。可参考 README.md 手动安装。
:fail
if /i not "%~1"=="--check" pause
popd
exit /b 1
:cancelled
popd
exit /b 0
