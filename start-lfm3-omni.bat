@echo off
rem LFM3-Omni-2B (Q6_K, 1.4 GB, and 0.9 GB for pictures and sound) in our own engine: on the graphics card if 5 GB of its memory are free, otherwise on the unit inside the processor (--igpu: always there)
rem   It understands text, pictures and recordings, and it can speak.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-lfm3-omni.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%OMNI%" --mmproj "%OMNI_VISION%" --takes image,audio -c 32768 --batch 512 --park-gib 1 --open %*
if errorlevel 1 pause
