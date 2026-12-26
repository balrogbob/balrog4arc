@echo off
rem install_oneapi.bat url components: installs Intel's compiler on a build machine, as github.com/oneapi-src/oneapi-ci (MIT) does it.
curl.exe -sSL --retry 5 --retry-delay 5 -o "%TEMP%\oneapi.exe" "%~1" || exit /b 1
start "" /b /wait "%TEMP%\oneapi.exe" -s -x -f "%TEMP%\oneapi_files" --log "%TEMP%\extract.log"
del "%TEMP%\oneapi.exe"
"%TEMP%\oneapi_files\bootstrapper.exe" -s --action install --components=%~2 --eula=accept -p=NEED_VS2017_INTEGRATION=0 -p=NEED_VS2019_INTEGRATION=0 -p=NEED_VS2022_INTEGRATION=0 --log-dir="%TEMP%"
set CODE=%ERRORLEVEL%
rd /s /q "%TEMP%\oneapi_files"
exit /b %CODE%
