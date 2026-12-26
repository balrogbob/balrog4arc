@echo off
rem Qwen3-Coder-Next with a quarter of its experts merged away (REAM, 384 experts per layer, Q4_K_S, 34.5 GB): 131,072 tokens of context, int8.
rem   About half of the experts wait in system RAM and trade places with those on the card: about 27 GB of RAM must be free.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen3-coder-next.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%QWEN3_CODER_NEXT%" -c 131072 --kv int8 --batch 2048 --open %*
if errorlevel 1 pause
