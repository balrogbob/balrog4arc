@echo off
rem ACE-Step 1.5: songs from a description and lyrics, on the Audio tab of the page and at /v1/audio/music.
rem   With the song planner (ACE_PLANNER): it chooses tempo and key and sketches the melody. Without it songs are made sooner.
rem   With the full music model (ACE_FULL): every song can be made fast or in full quality, which takes several times as long.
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
if defined ACE_FULL set MORE=%MORE% --music-full "%ACE_FULL%"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%ACE%" --name ace-step --music-encoder "%ACE_ENCODER%" --music-vae "%ACE_VAE%" %MORE% --open %*
if errorlevel 1 pause
