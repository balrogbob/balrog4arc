@echo off
rem Qwen3-0.6B (Q5_K_M, 0.4 GB) on the graphics unit inside the processor: the smallest model here, quick and not very knowing. It also drafts for larger models (--draft-model)
rem   --device arc runs it on the graphics card instead.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen3-0.6b.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%QWEN3_SMALL%" --open-think --igpu -c 32768 --batch 512 --park-gib 1 --port 8487 --open %*
if errorlevel 1 pause
