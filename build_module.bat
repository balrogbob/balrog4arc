@echo off
rem Usage: build_module.bat name ["model.gguf" ["mtp.gguf"]]
rem With a model, first generates modules\name\config.hpp from it. Then builds the module DLL and the host program.
setlocal
set "N=%~1"
if "%N%"=="" (echo usage: build_module.bat name ["model.gguf"] & exit /b 1)
if not "%~2"=="" (python -I "%~dp0tools\make_module.py" "%~2" "%N%" %3 || exit /b 1)
if not exist "%~dp0modules\%N%\config.hpp" (echo no modules\%N%\config.hpp: give the model path too & exit /b 1)
set /p SIG=<"%~dp0modules\%N%\signature.txt"
call "%~dp0tools\oneapi.bat" || exit /b 1
if not exist "%~dp0bin\modules" mkdir "%~dp0bin\modules"
rem A module for the processor's graphics unit has the file jit.txt: this compiler cannot build for that chip, so the driver compiles the kernels when they first run.
set GPU=icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device dg2-g10"
if exist "%~dp0modules\%N%\jit.txt" set GPU=icpx -fsycl
set "W=-Wno-deprecated-declarations -Wno-shift-op-parentheses -Wno-bitwise-op-parentheses"
%GPU% -O3 -std=c++20 %W% -shared -DB4A_CONFIG="\"../modules/%N%/config.hpp\"" "%~dp0src\module.cpp" -o "%~dp0bin\new-%N%.dll" > "%~dp0bin\build-%N%.log" 2>&1
if errorlevel 1 (type "%~dp0bin\build-%N%.log" & exit /b 1)
if not exist "%~dp0modules\%N%\jit.txt" python -I "%~dp0tools\check_registers.py" "%~dp0bin\new-%N%.dll" || exit /b 1
del /q "%~dp0bin\modules\%N%.????????????????.dll" 2>nul
move /y "%~dp0bin\new-%N%.dll" "%~dp0bin\modules\%N%.%SIG%.dll" >nul || exit /b 1
del /q "%~dp0bin\new-%N%.*" 2>nul
rem A second module for the processor, if the model has an engine for it (engine_cpu.hpp). It needs no graphics driver.
if exist "%~dp0modules\%N%\cpu.txt" (
  if not exist "%~dp0bin\modules\cpu" mkdir "%~dp0bin\modules\cpu"
  icpx -O3 -std=c++20 %W% -shared -DB4A_CPU -DB4A_CONFIG="\"../modules/%N%/config.hpp\"" "%~dp0src\module.cpp" -o "%~dp0bin\modules\cpu\%N%.%SIG%.dll" >> "%~dp0bin\build-%N%.log" 2>&1 || (type "%~dp0bin\build-%N%.log" & exit /b 1)
  del /q "%~dp0bin\modules\cpu\%N%.%SIG%.exp" "%~dp0bin\modules\cpu\%N%.%SIG%.lib" 2>nul
)
findstr /i "spill error" "%~dp0bin\build-%N%.log"
icpx -O2 -std=c++20 %W% "%~dp0src\balrog.cpp" -o "%~dp0bin\balrog.exe" > "%~dp0bin\build-balrog.log" 2>&1
if errorlevel 1 (type "%~dp0bin\build-balrog.log" & exit /b 1)
echo build ok: %N%
