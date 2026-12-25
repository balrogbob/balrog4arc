@echo off
rem ACE-Step 1.5: songs from a description and lyrics, on the Audio tab of the page and at /v1/audio/music.
rem   With the song planner (ACE_PLANNER): it chooses tempo and key and sketches the melody. Without it songs are made sooner.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-ace-step.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "MORE="
if defined ACE_PLANNER set MORE=--music-planner "%ACE_PLANNER%"
python "%~dp0serve\server.py" "%ACE%" --name ace-step --music-encoder "%ACE_ENCODER%" --music-vae "%ACE_VAE%" %MORE% --open %*
if errorlevel 1 pause
