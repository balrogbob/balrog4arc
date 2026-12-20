@echo off
rem Usage: run.bat program [arguments]   e.g. run.bat bench_moe 8
setlocal
set "VS2022INSTALLDIR=C:\Program Files\Microsoft Visual Studio\2022\Professional"
call "C:\Program Files (x86)\Intel\oneAPI\2025.3\oneapi-vars.bat" --force >nul 2>&1
set ZES_ENABLE_SYSMAN=1
set UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
set "T=%~1"
for /f "tokens=1,*" %%a in ("%*") do "%~dp0bin\%T%.exe" %%b
