@echo off
rem Inkling-2-Mini (IQ3_S)
rem   98,304 tokens of context, int8, all in VRAM. DSpark drafter, 7 drafts.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-inkling.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
python "%~dp0serve\server.py" "%INKLING%" --mtp "%INKLING_DSPARK%" --draft 7 -c 98304 --kv int8 --batch 1024 --template "%INKLING_TEMPLATE%" --open %*
if errorlevel 1 pause
