@echo off
rem All models in models.json behind one address. A request for a model that is not loaded swaps it in; the first in the list loads at the start.
rem   Conversations are saved to the cache folder when a model is unloaded (up to 8 GiB, --keep-gib 0 turns it off). They hold what was said.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-all-models.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
python "%~dp0serve\server.py" --models "%~dp0models.json" --open %*
if errorlevel 1 pause
