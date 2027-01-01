@echo off
rem Anima: illustrations and anime from words, on the Pictures tab of the page and at /v1/images/generations. Only on the Arc graphics card.
rem   Fast: 8 steps with the turbo LoRA, if ANIMA_FAST_LORA is set. Full quality: 30 steps.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-anima.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "MORE="
if defined ANIMA_LORAS set MORE=--loras "%ANIMA_LORAS%"
if defined ANIMA_CONTROLS set MORE=%MORE% --controls "%ANIMA_CONTROLS%"
if defined ANIMA_DEPTH set MORE=%MORE% --depth-model "%ANIMA_DEPTH%"
if defined ANIMA_FAST_LORA set MORE=%MORE% --fast-lora "%ANIMA_FAST_LORA%"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%ANIMA%" --name anima --image-family anima --image-encoder "%ANIMA_ENCODER%" --image-vae "%ANIMA_VAE%" --image-tokenizer "%ANIMA_TOKENIZER%" --image-tokenizer2 "%ANIMA_T5_TOKENIZER%" %MORE% --open %*
if errorlevel 1 pause
