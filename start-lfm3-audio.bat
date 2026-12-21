@echo off
rem LFM3-Audio-2B in llama.cpp's llama-server (LLAMA_SERVER, b13368 or newer), behind this server's chat page and API.
rem   It understands text and recordings. A recording sent alone is written down.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-lfm3-audio.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
python "%~dp0serve\server.py" "%LFM_AUDIO%" --in-llama "%LLAMA_SERVER%" --mmproj "%LFM_AUDIO_ENCODER%" --takes audio -c 32768 --open %*
if errorlevel 1 pause
