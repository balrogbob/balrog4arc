@echo off
rem Chat page, monitor and OpenAI-compatible API.  Usage: serve.bat "model.gguf" [--mtp "mtp.gguf"] [-c 131072] [--help]
python "%~dp0serve\server.py" %*
