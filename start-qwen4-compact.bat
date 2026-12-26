@echo off
rem Qwen4-35B-A3B Compact, as made by Strata: experts of about 2 bits a weight
rem It can repeat itself endlessly in long thinking. For agents, start-qwen4.bat is the better choice.
rem   131,072 tokens of context, int8. Drafts with the MTP layer of the ordinary Qwen4 file (QWEN4), 3 drafts; without that file it runs alone.
rem   Its tokenizer comes from QWEN4 too, or from COMPACT_TOKENIZER (a tokenizer.json) if that is set. Images, if QWEN4_VISION is set.
rem   Its n-gram table (21 GB) stays on disk: keep Qwen4-35B-A3B-PLE-Q8_0.gguf in the same folder, on an SSD.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen4-compact.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if not defined COMPACT_TOKENIZER set "COMPACT_TOKENIZER=%QWEN4%"
set "EYES="
if defined QWEN4_VISION set EYES=--mmproj "%QWEN4_VISION%"
set "GUESS="
if defined QWEN4 set GUESS=--mtp "%QWEN4%" --draft 3
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%QWEN4_COMPACT%" --tokenizer "%COMPACT_TOKENIZER%" %GUESS% %EYES% -c 131072 --kv int8 --batch 1024 --open %*
if errorlevel 1 pause
