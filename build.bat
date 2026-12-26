@echo off
rem Usage: build.bat [bench_moe ^| load_model ^| diag_latency ^| diag_ablate]
rem Ahead-of-time build for dg2-g10 (A770M and A770). The log shows any register spills.
setlocal
set "T=%~1"
if "%T%"=="" set "T=bench_moe"
call "%~dp0tools\oneapi.bat" || exit /b 1
if not exist "%~dp0bin" mkdir "%~dp0bin"
icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device dg2-g10" -O3 -std=c++20 -Wno-deprecated-declarations -Wno-shift-op-parentheses -Wno-bitwise-op-parentheses "%~dp0src\%T%.cpp" -o "%~dp0bin\%T%.exe" > "%~dp0bin\build-%T%.log" 2>&1
if errorlevel 1 (type "%~dp0bin\build-%T%.log" & exit /b 1)
findstr /i "spill warning error" "%~dp0bin\build-%T%.log"
echo build ok: %T%
