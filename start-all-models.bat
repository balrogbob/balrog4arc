@echo off
rem All models in models.json behind one address. A request for a model that is not loaded swaps it in; the first in the list loads at the start.
rem   Conversations are saved to the cache folder when a model is unloaded (up to 8 GiB, --keep-gib 0 turns it off). They hold what was said.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-all-models.bat --port 9000 --no-open
setlocal
rem   Without that file the server starts too: the page can download models (tab Downloads) and writes it.
if exist "%~dp0local-paths.bat" call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" --models "%~dp0models.json" --open %*
if errorlevel 1 pause
