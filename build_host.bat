@echo off
rem Builds only the host program, bin\balrog.exe. Stop the server first: it keeps the file open.
setlocal
call "%~dp0tools\oneapi.bat" || exit /b 1
icpx -O2 -std=c++20 -Wno-deprecated-declarations "%~dp0src\balrog.cpp" -o "%~dp0bin\new-balrog.exe" > "%~dp0bin\build-balrog.log" 2>&1
if errorlevel 1 (type "%~dp0bin\build-balrog.log" & exit /b 1)
move /y "%~dp0bin\new-balrog.exe" "%~dp0bin\balrog.exe" >nul || exit /b 1
echo build ok: balrog.exe
