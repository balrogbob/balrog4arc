@echo off
rem Mistral 5 Nano Concise (Q4_K_M, 512 experts per layer, 53 GB) with the settings that work best on a 16 GB Arc A770M (results-mistral-a770m.txt):
rem   the experts that do not fit on the card wait in system RAM: about 48 GB must be free, so close other large programs first.
rem   Loading goes on in the background after the start. Until it ends (13 minutes from an SSD in a USB enclosure that gave about 66 MB/s), answers can take minutes.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-mistral-5-nano.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%MISTRAL5%" --mtp "%MISTRAL5%" --draft 3 -c 131072 --kv tq4 --batch 2048 --park-gib 2 --open %*
if errorlevel 1 pause
