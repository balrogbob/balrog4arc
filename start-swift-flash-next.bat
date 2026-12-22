@echo off
rem Swift Flash Next (a fine-tune of Qwen3.8 Flash Next; GSQ-RCO IQ3_S, 512 experts per layer, 83.7 GB with its n-gram table)
rem   65,536 tokens of context, int8. No drafter exists for it here yet.
rem   Its experts (47 GiB) are spread over the card, system RAM and the file: close other large programs first, about 50 GB of RAM should be free.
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
python "%~dp0serve\server.py" "%SWIFT_FLASH%" -c 65536 --kv int8 --batch 2048 --park-gib 1 --load-timeout 20 --open %*
if errorlevel 1 pause
