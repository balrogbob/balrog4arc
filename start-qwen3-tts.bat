@echo off
rem Qwen3-TTS: speech with ready-made voices, voices from a description and voices from a recording, on the Audio tab of the page and at /v1/audio/speech.
rem   One of its folders is enough: QWEN_TTS (ready-made), QWEN_TTS_DESIGN (from a description), QWEN_TTS_CLONE (from a recording).
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen3-tts.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "MORE="
if defined QWEN_TTS set MORE=--speech-ready "%QWEN_TTS%"
if defined QWEN_TTS_DESIGN set MORE=%MORE% --speech-design "%QWEN_TTS_DESIGN%"
if defined QWEN_TTS_CLONE set MORE=%MORE% --speech-clone "%QWEN_TTS_CLONE%"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" --name qwen3-tts %MORE% --open %*
if errorlevel 1 pause
