@echo off
rem Inkling-2-Mini (IQ3_S)
rem   131,072 tokens of context, tq4, all in VRAM. DSpark drafter, 7 drafts. Images, if INKLING_VISION is set: the encoder
rem   takes 0.12 GiB of VRAM.
rem   With less VRAM, experts wait in system RAM. For about 8 GB: start-inkling.bat -c 32768, for 12 GB: -c 65536
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-inkling.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "EYES="
if defined INKLING_VISION set EYES=--mmproj "%INKLING_VISION%"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%INKLING%" --mtp "%INKLING_DSPARK%" %EYES% -c 131072 --draft 7 --kv tq4 --batch 1024 --template "%INKLING_TEMPLATE%" --open %*
if errorlevel 1 pause
