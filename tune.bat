@echo off
rem Finds the fastest settings for one model of models.json on this computer: tune.bat swift-flash-next
rem   For models whose missing experts the CPU computes (Swift Flash Next, Qwen3.8 Flash Next). Takes some minutes after loading. Stop the server first.
rem   The result goes to the folder tuning, and every later start of the model uses it. Tune again after a change of the CPU's power limit.
setlocal
if "%~1"=="" (
  echo Which model? For example: tune.bat swift-flash-next
  exit /b 1
)
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" --models "%~dp0models.json" --tune %*
if errorlevel 1 pause
