@echo off
rem Swift Flash Next (a fine-tune of Qwen3.8 Flash Next; GSQ-RCO IQ3_S, 512 experts per layer, 83.7 GB with its n-gram table)
rem   65,536 tokens of context, int8. 3 drafts with the MTP layer, if FLASH_MTP is set (made by tools\pack_flash_mtp.py).
rem   Its experts (47 GiB) are spread over the card, system RAM and the file: close other large programs first, about 50 GB of RAM should be free.
rem   The CPU computes those that are not on the card. B4A_SPLIT: percent of them sent over the bus instead (default 12). B4A_CPU_THREADS: threads.
rem   It loads in about 3 minutes from an SSD that reads 320 MB/s.
rem   Its n-gram table (28.8 GB) stays on disk and is read 16 rows at a time: if the model's drive is slow at that, put a copy on an SSD and name it in B4A_NGRAM.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-swift-flash-next.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
set "GUESS="
if defined FLASH_MTP set GUESS=--mtp "%FLASH_MTP%" --draft 3
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" "%SWIFT_FLASH%" %GUESS% -c 65536 --kv int8 --batch 3072 --park-gib 1 --load-timeout 20 --open %*
if errorlevel 1 pause
