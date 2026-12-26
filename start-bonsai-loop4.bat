@echo off
rem Ternary-Bonsai-2.5-27B-Loop4 with a DFlash2 drafter, with the settings that work best on a 16 GB Arc A770M (results-loop4-a770m.txt):
rem   131,072 tokens of context, int8/int4 cache, up to 7 drafts per round, prompts read 2,048 tokens at a time.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-bonsai-loop4.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "EYES="
if defined LOOP4_VISION set EYES=--mmproj "%LOOP4_VISION%"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%LOOP4%" --mtp "%LOOP4_DFLASH%" %EYES% --draft 7 -c 131072 --kv int8/int4 --batch 2048 --open %*
if errorlevel 1 pause
