@echo off
rem Qwen3.8-27B-ASCII-Condensed (IQ4_XS) with the settings that work best on a 16 GB Arc A770M (results-27b-a770m.txt):
rem   65,536 tokens of context, int8 keys and int4 values, 45,056 of them in VRAM. DFlash2 drafter, 7 drafts.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-condensed.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%CONDENSED%" --mtp "%LOOP4_DFLASH%" --draft 7 -c 65536 --kv int8/int4 --batch 2048 --open %*
if errorlevel 1 pause
