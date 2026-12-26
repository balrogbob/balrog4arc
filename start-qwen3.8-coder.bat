@echo off
rem Qwen3.8 Coder (Qwen3.8 Flash Next with half of its experts pruned; GSQ-RCO IQ1_M, 256 experts per layer, 29.6 GB)
rem   131,072 tokens of context, int8. No drafter; start-qwen3.8-coder-mtp.bat tries that of Flash Next.
rem   All experts have a copy in system RAM, and those used most of late move onto the card: about 30 GB must be free.
rem   Its n-gram table (28.8 GB, the second file) stays on disk. On a slow drive it is read into RAM in the background, if 32 GB are still free.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen3.8-coder.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%QWEN38_CODER%" -c 131072 --kv int8 --batch 4096 --open %*
if errorlevel 1 pause
