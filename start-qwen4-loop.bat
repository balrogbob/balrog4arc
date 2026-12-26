@echo off
rem Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) with its Loop adapter: layers 12-27 run a second time on each token, with LoRAs
rem   (QWEN4_LOOP, Qwen4-35B-A3B-Loop.safetensors). Drafts with its own MTP layer, 3 drafts. 131,072 tokens of context, int8.
rem   About 0.6 times the speed of start-qwen4-mtp.bat (code 48 against 77 tok/s, prompts 508 against 858 tok/s at 10K); recall 20 of 20 at 125K.
rem   Its n-gram table (21 GB) stays on disk: put it in the model's folder, on an SSD.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen4-loop.bat --port 9000 --no-open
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
python "%~dp0serve\server.py" "%QWEN4%" --mtp "%QWEN4%" --loop "%QWEN4_LOOP%" %EYES% --draft 3 -c 131072 --kv int8 --batch 1024 --open %*
if errorlevel 1 pause
