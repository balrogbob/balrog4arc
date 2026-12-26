@echo off
rem Ternary-Bonsai-2-27B swift_unc (PQ2_0) with the settings that work best on a 16 GB Arc A770M (results-27b-a770m.txt):
rem   131,072 tokens of context, int8 keys and int4 values, all in VRAM. DFlash2 drafter made for the Condensed model, 3 drafts.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-bonsai-swift-unc.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "EYES="
if defined SWIFT_UNC_VISION set EYES=--mmproj "%SWIFT_UNC_VISION%"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%SWIFT_UNC%" --mtp "%LOOP4_DFLASH%" %EYES% --draft 3 -c 131072 --kv int8/int4 --batch 2048 --open %*
if errorlevel 1 pause
