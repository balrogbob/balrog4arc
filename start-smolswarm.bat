@echo off
rem SmolSwarm-9B (i1-Q4_K_M) with the settings that work best on a 16 GB Arc A770M (results-smolswarm-a770m.txt):
rem   8 conversations at once (results-parallel-a770m.txt), each with 57,344 tokens of context, int8 cache, all in VRAM.
rem   For one long conversation: -c 131072 --seats 1. No drafter exists for it.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-smolswarm.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%SMOLSWARM%" -c 57344 --seats 8 --kv int8 --batch 2048 --open %*
if errorlevel 1 pause
