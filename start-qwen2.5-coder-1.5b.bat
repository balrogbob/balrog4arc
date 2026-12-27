@echo off
rem Qwen2.5-Coder-1.5B Instruct (Q5_K_M, 1.1 GB) on the graphics unit inside the processor: a small quick model for code. It also drafts for larger models (--draft-model)
rem   --device arc runs it on the graphics card instead.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen2.5-coder-1.5b.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%QWEN25_CODER_15B%" --igpu -c 32768 --batch 512 --park-gib 1 --port 8489 --open %*
if errorlevel 1 pause
