@echo off
rem Sets up Intel's compiler and Visual Studio 2022, whichever edition is installed. The build scripts call this.
if not defined VS2022INSTALLDIR for %%d in ("%ProgramFiles%\Microsoft Visual Studio\2022\Professional" "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise" "%ProgramFiles%\Microsoft Visual Studio\2022\Community" "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools") do if not defined VS2022INSTALLDIR if exist "%%~d\VC\Tools\MSVC" set "VS2022INSTALLDIR=%%~d"
if not defined VS2022INSTALLDIR (echo Visual Studio 2022 with the C++ tools was not found & exit /b 1)
if not defined ONEAPI_ROOT set "ONEAPI_ROOT=%ProgramFiles(x86)%\Intel\oneAPI"
if exist "%ONEAPI_ROOT%\2025.3\oneapi-vars.bat" (call "%ONEAPI_ROOT%\2025.3\oneapi-vars.bat" --force >nul 2>&1) else call "%ONEAPI_ROOT%\setvars.bat" --force >nul 2>&1
where icpx >nul 2>&1 || (echo Intel's compiler was not found: install the oneAPI Base Toolkit 2025.3 & exit /b 1)
exit /b 0
