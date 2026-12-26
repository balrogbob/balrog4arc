@echo off
rem SenseNova-Loop-9B (Q4_K_M) with the settings that work best on a 16 GB Arc A770M (results-sensenova-a770m.txt):
rem   131,072 tokens of context, int8 cache, all in VRAM. Its DFlash drafter guesses 7 tokens at a time.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-sensenova.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%SENSENOVA%" --mtp "%SENSENOVA_DFLASH%" --draft 7 -c 131072 --kv int8 --batch 1024 --open %*
if errorlevel 1 pause
