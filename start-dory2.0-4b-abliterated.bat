@echo off
rem Dory2.0-4B without refusals (abliterated, Q6_K, 3.4 GB) on the graphics unit inside the processor: a small looped model for code, tools and maths, which needs no graphics card
rem   Made for an Iris Xe (here of an i7-12700H). It takes 4.5 GB of system RAM and no video memory, so it can run beside a large model, here on its own port.
rem   --loop-passes 1 to 4: how often it runs its middle layers. More answers better and is slower; NVIDIA advises 2, or 4 for hard work with tools. The chat page can change it too.
rem   --device arc runs it on the graphics card instead: about six times as fast, but it then takes video memory from a large model there.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-dory2.0-4b-abliterated.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%DORY2_ABLITERATED%" --igpu --loop-passes 2 -c 65536 --batch 512 --park-gib 1 --port 8486 --open %*
if errorlevel 1 pause
