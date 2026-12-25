@echo off
rem Builds the image encoders: bin\vision_qwen.dll, and bin\media_lfm.dll, which also hears and speaks (LFM3). The graphics driver compiles the kernels of the second when it is first used,
rem so that it runs on the card as well as on the graphics unit inside the processor.
setlocal
set "VS2022INSTALLDIR=C:\Program Files\Microsoft Visual Studio\2022\Professional"
call "C:\Program Files (x86)\Intel\oneAPI\2025.3\oneapi-vars.bat" --force >nul 2>&1
set "W=-Wno-deprecated-declarations -Wno-shift-op-parentheses -Wno-bitwise-op-parentheses"
icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device dg2-g10" -O3 -std=c++20 %W% -shared "%~dp0src\vision_qwen.cpp" -o "%~dp0bin\new-vision_qwen.dll" > "%~dp0bin\build-vision.log" 2>&1
if errorlevel 1 (type "%~dp0bin\build-vision.log" & exit /b 1)
python -I "%~dp0tools\check_registers.py" "%~dp0bin\new-vision_qwen.dll" || exit /b 1
move /y "%~dp0bin\new-vision_qwen.dll" "%~dp0bin\vision_qwen.dll" >nul || exit /b 1
del /q "%~dp0bin\new-vision_qwen.*" 2>nul
findstr /i "spill error" "%~dp0bin\build-vision.log"
echo build ok: vision_qwen
icpx -fsycl -O3 -std=c++20 %W% -shared "%~dp0src\media_lfm.cpp" -o "%~dp0bin\new-media_lfm.dll" > "%~dp0bin\build-media.log" 2>&1
if errorlevel 1 (type "%~dp0bin\build-media.log" & exit /b 1)
move /y "%~dp0bin\new-media_lfm.dll" "%~dp0bin\media_lfm.dll" >nul || exit /b 1
del /q "%~dp0bin\new-media_lfm.*" 2>nul
echo build ok: media_lfm
