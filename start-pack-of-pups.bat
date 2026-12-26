@echo off
rem Pack-of-Pups (PTQ1_S): a ternary model derived from Qwen4-35B-A3B
rem   131,072 tokens of context, int8. Drafts with the MTP layer of the ordinary Qwen4 file (QWEN4), 3 drafts; without that file it runs alone.
rem   Images, if QWEN4_VISION is set. Its n-gram table (4.5 GB) is inside the model file and stays on disk: keep the file on an SSD.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-pack-of-pups.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "EYES="
if defined QWEN4_VISION set EYES=--mmproj "%QWEN4_VISION%"
set "GUESS="
if defined QWEN4 set GUESS=--mtp "%QWEN4%" --draft 3
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%PUPS%" %GUESS% %EYES% -c 131072 --kv int8 --batch 1024 --open %*
if errorlevel 1 pause
