@echo off
rem Usage: run.bat program [arguments]   e.g. run.bat bench_moe 8
setlocal
if exist "%~dp0bin\runtime" (set "PATH=%~dp0bin\runtime;%PATH%") else call "%~dp0tools\oneapi.bat" || exit /b 1
set ZES_ENABLE_SYSMAN=1
set UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
set "T=%~1"
for /f "tokens=1,*" %%a in ("%*") do "%~dp0bin\%T%.exe" %%b
