@echo off
rem MOSS-Image: pictures from words, on the Pictures tab of the page and at /v1/images/generations.
rem   Fast: 8 steps with the 8-step LoRA, if MOSS_FAST_LORA is set. Full quality: 25 steps.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-moss-image.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "MORE="
if defined MOSS_LORAS set MORE=--loras "%MOSS_LORAS%"
if defined MOSS_FAST_LORA set MORE=%MORE% --fast-lora "%MOSS_FAST_LORA%"
python "%~dp0serve\server.py" "%MOSS%" --name moss-image --image-encoder "%MOSS_ENCODER%" --image-vae "%MOSS_VAE%" --image-tokenizer "%MOSS_TOKENIZER%" %MORE% --open %*
if errorlevel 1 pause
