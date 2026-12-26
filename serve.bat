@echo off
setlocal
rem Chat page, monitor and OpenAI-compatible API.  Usage: serve.bat "model.gguf" [--mtp "mtp.gguf"] [-c 131072] [--help]
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" %*
