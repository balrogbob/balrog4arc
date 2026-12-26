@echo off
rem Qwen3.6-35B-A3B with the settings that work best on a 16 GB Arc A770M (results-server-a770m.txt, results-mtp-a770m.txt):
rem   131,072 tokens of context, int8 cache, all of it in VRAM, 1 draft per round, prompts read 2,048 tokens at a time.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen3.6.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "EYES="
if defined QWEN36_VISION set EYES=--mmproj "%QWEN36_VISION%"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%QWEN36%" --mtp "%QWEN36_MTP%" %EYES% --draft 1 -c 131072 --kv int8 --batch 2048 --open %*
if errorlevel 1 pause
