@echo off
rem Copies the parts of Intel's and Microsoft's runtimes that the engines need to bin\runtime, so that they run on a computer without oneAPI. Both companies list these files as
rem free to pass on with a program: share\doc\compiler\credist.txt of oneAPI, and the Redist folder of Visual Studio. The server and run.bat use bin\runtime when it is there.
setlocal
call "%~dp0oneapi.bat" || exit /b 1
set "TO=%~dp0..\bin\runtime"
if not exist "%TO%" mkdir "%TO%"
for %%f in (sycl8.dll ur_win_proxy_loader.dll ur_loader.dll ur_adapter_level_zero.dll umf.dll libhwloc-15.dll libmmd.dll svml_dispmd.dll) do (
  set "AT="
  for /f "delims=" %%p in ('where %%f 2^>nul') do if not defined AT call :take "%%p"
  if not exist "%TO%\%%f" (echo %%f was not found & exit /b 1)
)
for /d %%d in ("%VS2022INSTALLDIR%\VC\Redist\MSVC\14.*") do if exist "%%d\x64\Microsoft.VC143.CRT\vcruntime140.dll" set "CRT=%%d\x64\Microsoft.VC143.CRT"
for %%f in (msvcp140.dll msvcp140_atomic_wait.dll vcruntime140.dll vcruntime140_1.dll) do copy /y "%CRT%\%%f" "%TO%\" >nul || (echo %%f was not found & exit /b 1)
for /f "delims=" %%p in ('where icpx') do if exist "%%~dpp..\share\doc\compiler\credist.txt" copy /y "%%~dpp..\share\doc\compiler\credist.txt" "%TO%\intel-redistributables.txt" >nul
echo runtime ok
exit /b 0
:take
set "AT=%~1"
copy /y "%~1" "%TO%\" >nul
exit /b 0
