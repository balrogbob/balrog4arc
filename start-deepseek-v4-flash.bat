@echo off
rem DeepSeek V4 Flash with 144 experts per layer (the REAM pruning, IQ2_XXS and Q2_K, 52 GB) with the settings that work best on a 16 GB Arc A770M:
rem   the experts that do not fit on the card wait in system RAM: about 48 GB must be free, so close other large programs first.
rem   Loading goes on in the background after the start. Until it ends (many minutes from a slow drive), answers can take minutes.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-deepseek-v4-flash.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%DEEPSEEK4%" -c 131072 --kv tq4 --batch 1024 --park-gib 2 --open %*
if errorlevel 1 pause
