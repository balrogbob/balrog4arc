@echo off
rem SeedVR2-7B: makes pictures larger and adds the detail, on the Pictures tab of the page and at /v1/images/upscale. 1024 x 1024 becomes 4096 x 4096.
rem   Here it runs alone. To make pictures as well, use start-moss-image.bat, which offers it too.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-seedvr2.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" --name seedvr2 --upscaler "%SEEDVR2%" --upscaler-vae "%SEEDVR2_VAE%" --open %*
if errorlevel 1 pause
