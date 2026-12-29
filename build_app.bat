@echo off
rem Builds balrog4arc.exe, the window around the page (app\app.cpp). It needs Microsoft's WebView2 kit, which is fetched once, 10 MB, and checked.
setlocal
call "%~dp0tools\oneapi.bat" || exit /b 1
set "VER=1.0.4443.33"
set "KIT=%~dp0cache\webview2\%VER%"
if not exist "%KIT%\build\native\include\WebView2.h" powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\get_webview2.ps1" "%VER%" "%KIT%" || exit /b 1
if not exist "%~dp0bin" mkdir "%~dp0bin"
rc /nologo /fo "%~dp0bin\app.res" "%~dp0app\app.rc" || exit /b 1
cl /nologo /std:c++20 /O2 /MT /EHsc /utf-8 /W3 /DUNICODE /D_UNICODE /DNOMINMAX /I "%KIT%\build\native\include" /Fo"%~dp0bin\app.obj" /Fe"%~dp0bin\new-balrog4arc.exe" "%~dp0app\app.cpp" "%~dp0bin\app.res" /link /SUBSYSTEM:WINDOWS "%KIT%\build\native\x64\WebView2LoaderStatic.lib" user32.lib gdi32.lib shell32.lib ole32.lib advapi32.lib comctl32.lib dwmapi.lib winhttp.lib cabinet.lib shlwapi.lib version.lib || exit /b 1
move /y "%~dp0bin\new-balrog4arc.exe" "%~dp0bin\balrog4arc.exe" >nul || exit /b 1
echo build ok: balrog4arc.exe
