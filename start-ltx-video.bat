@echo off
rem LTX-2.5: videos with sound from words, or from pictures that become frames of them, on the Video tab of the page and at /v1/videos.
rem   Up to 5 seconds at 1280 x 704, longer in smaller sizes. Needs ffmpeg in the PATH and about 21 GB of free system RAM.
rem   With a chat model and MOSS-Image beside it (start-all-models.bat), the chat model can draw the first frame itself and make the video.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-ltx-video.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
set "MORE="
if defined FILM set MORE=--video-filler "%FILM%"
python "%~dp0serve\server.py" --video-model "%LTX%" --video-encoder "%LTX_ENCODER%" --video-vae "%LTX_VAE%" --video-sound-vae "%LTX_SOUND_VAE%" --video-upscaler "%LTX_UPSCALER%" %MORE% --open %*
if errorlevel 1 pause
