@echo off
rem VibeThinker-3B (Q5_K_M, 2.2 GB) on the graphics unit inside the processor: a small model for maths and code that needs no graphics card
rem   Made for an Iris Xe (here of an i7-12700H). It takes 3 GB of system RAM and no video memory, so it can run beside a large model, here on its own port.
rem   --device arc runs it on the graphics card instead: about four times as fast, but it then takes video memory from a large model there.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-vibethinker-3b.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%VIBETHINKER%" --open-think --igpu -c 32768 --batch 512 --park-gib 1 --port 8485 --open %*
if errorlevel 1 pause
