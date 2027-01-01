@echo off
rem Qwen3-Coder-Next with 192 of its 512 experts per layer left (REAP), and without refusals (IQ4_XS, 16.9 GB): 131,072 tokens of context, int8.
rem   Most of its experts fit on the card, so it writes about twice as fast as the REAM version. Made for programming: it has lost much of its other knowledge.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen3-coder-next-reap192.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%QWEN3_CODER_REAP192%" -c 131072 --kv int8 --batch 2048 --open %*
if errorlevel 1 pause
