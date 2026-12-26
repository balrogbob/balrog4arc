@echo off
rem Qwen3.6-35B-A3B with half of its experts pruned, for programming only (results-reap50-a770m.txt):
rem   262,144 tokens of context, tq4 cache, everything in VRAM, 2 drafts per round from the MTP layer of Qwen3.6.
rem   It has lost most general knowledge and languages other than English: use start-qwen3.6.bat for those.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen3.6-coding-reap50.bat --port 9000 --no-open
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
python "%~dp0serve\server.py" "%QWEN36_REAP50%" --mtp "%QWEN36_MTP%" %EYES% --draft 2 -c 262144 --kv tq4 --batch 2048 --open %*
if errorlevel 1 pause
