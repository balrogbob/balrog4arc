@echo off
rem Hy4 Flash (Strata's version for 96 GB, 512 experts per layer, 89.6 GB, and its n-gram memory, 67.6 GB, in the same folder)
rem   Its experts (84 GB) are spread over the card, system RAM and the file. Meant for 128 GB of RAM; with 64 GB many are read from the drive for every token.
rem   Loading goes on in the background after the start.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-hy4-flash.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%HY4%" --mmproj "%HY4_VISION%" -c 65536 --kv tq4 --batch 2048 --park-gib 2 --open %*
if errorlevel 1 pause
