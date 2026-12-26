@echo off
rem Qwen4-35B-A3B (GSQ-RCO IQ3_XXS)
rem   131,072 tokens of context, int8. DFlash2 drafter, 3 drafts. Images, if QWEN4_VISION is set.
rem   Its n-gram table (21 GB) stays on disk: put it in the model's folder, on an SSD.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen4.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "EYES="
if defined QWEN4_VISION set EYES=--mmproj "%QWEN4_VISION%"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%QWEN4%" --mtp "%QWEN4_DFLASH%" %EYES% --draft 3 -c 131072 --kv int8 --batch 1024 --open %*
if errorlevel 1 pause
