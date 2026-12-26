@echo off
rem Muse-Glimmer-1.5-30B (IQ3_XXS)
rem   131,072 tokens of context, tq4. Layers that do not fit in VRAM wait in system RAM. DFlash2 drafter with blocks of 16: it guesses 15 tokens, and the engine checks 0, 3, 7 or all of them.
rem   Images, if MUSE_VISION is set: the encoder waits in system RAM (4 GB) and takes 0.22 GiB of VRAM.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-muse-glimmer.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "EYES="
if defined MUSE_VISION set EYES=--mmproj "%MUSE_VISION%"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%MUSE%" --mtp "%MUSE_DFLASH%" %EYES% -c 131072 --draft 15 --kv tq4 --batch 1024 --open %*
if errorlevel 1 pause
