@echo off
rem EXPERIMENTAL: Qwen3.8 Coder with a drafter that was made for another model, the MTP layer of Qwen3.8 Flash Next.
rem Qwen3.8 Coder (Qwen3.8 Flash Next with half of its experts pruned; GSQ-RCO IQ1_M, 256 experts per layer, 29.6 GB)
rem   131,072 tokens of context, int8. 3 drafts with Flash Next's MTP layer (FLASH_MTP, made by tools\pack_flash_mtp.py).
rem   Coder checks every draft, but passes of several tokens round differently: its answers can be worded differently than without drafts.
rem   All experts have a copy in system RAM, and those used most of late move onto the card: about 30 GB must be free.
rem   Its n-gram table (28.8 GB, the second file) stays on disk. On a slow drive it is read into RAM in the background, if 32 GB are still free.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-qwen3.8-coder-mtp.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if not defined FLASH_MTP (
  echo FLASH_MTP is not set in local-paths.bat. start-qwen3.8-coder.bat runs without a drafter.
  pause
  exit /b 1
)
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%QWEN38_CODER%" --mtp "%FLASH_MTP%" --draft 3 -c 131072 --kv int8 --batch 4096 --open %*
if errorlevel 1 pause
