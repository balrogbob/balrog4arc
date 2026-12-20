@echo off
setlocal
set "VS2022INSTALLDIR=C:\Program Files\Microsoft Visual Studio\2022\Professional"
call "C:\Program Files (x86)\Intel\oneAPI\2025.3\oneapi-vars.bat" --force >nul 2>&1
icpx -fsycl -O3 -std=c++17 -Wno-deprecated-declarations "%~dp0probe.cpp" -o "%~dp0probe.exe" || exit /b 1
echo build ok
