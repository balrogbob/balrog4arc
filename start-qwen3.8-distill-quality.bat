@echo off
rem Qwen3.8-35B-A3B-Distill (APEX I-Quality, 22.8 GB; the smaller file has start-qwen3.8-distill.bat) with the settings that work best on a 16 GB Arc A770M (results-distill-a770m.txt):
rem   131,072 tokens of context, int8 cache in VRAM. 2 drafts per round, prompts read 2,048 tokens at a time.
rem   About 45% of the experts wait in system RAM and trade places with those in VRAM as the text goes. It takes about 14 GB of RAM.
rem   The drafter is the MTP file made for this model. Qwen3.6 uses the same one.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen3.8-distill-quality.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "EYES="
if defined DISTILL38_VISION set EYES=--mmproj "%DISTILL38_VISION%"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%DISTILL38_QUALITY%" --mtp "%QWEN36_MTP%" %EYES% --draft 2 -c 131072 --kv int8 --batch 2048 --open %*
if errorlevel 1 pause
