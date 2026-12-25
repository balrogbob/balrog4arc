@echo off
rem Usage: build_xe.bat moss   makes bin\moss_xe.exe, for graphics units without XMX such as the Iris Xe (also test_moss, test_text, test_vae).
rem This compiler cannot build for those ahead of time, so the driver compiles the kernels when they first run.
setlocal
set "T=%~1"
if "%T%"=="" set "T=moss"
set "VS2022INSTALLDIR=C:\Program Files\Microsoft Visual Studio\2022\Professional"
call "C:\Program Files (x86)\Intel\oneAPI\2025.3\oneapi-vars.bat" --force >nul 2>&1
if not exist "%~dp0bin" mkdir "%~dp0bin"
icpx -fsycl -DMOSS_XE -O3 -std=c++20 -Wno-deprecated-declarations -Wno-shift-op-parentheses -Wno-bitwise-op-parentheses "%~dp0src\%T%.cpp" -o "%~dp0bin\%T%_xe.exe" > "%~dp0bin\build-%T%_xe.log" 2>&1
if errorlevel 1 (type "%~dp0bin\build-%T%_xe.log" & exit /b 1)
findstr /i "spill warning error" "%~dp0bin\build-%T%_xe.log"
echo build ok: %T%_xe
