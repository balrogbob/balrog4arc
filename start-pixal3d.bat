@echo off
rem Pixal3D: textured 3D models from a picture with four views of a thing, or one, on the 3D tab of the page and at /v1/3d/models.
rem   Any number of triangles from 500 to 2,000,000, with a relief map that keeps the fine detail. To download as .glb, .stl or .obj.
rem   With BiRefNet (BIREFNET in local-paths.bat, and build.bat cutout), the pictures can have any background.
rem   With MOSS-Image beside it (start-all-models.bat), a chat model can draw the views itself and turn them into a model.
rem The model paths come from local-paths.bat. Extra options can follow, for example: start-pixal3d.bat --port 9000 --no-open
setlocal
if not exist "%~dp0local-paths.bat" (
  echo Copy local-paths.example.bat to local-paths.bat and put your model paths in it.
  pause
  exit /b 1
)
call "%~dp0local-paths.bat"
if exist "%~dp0python\python.exe" set "PATH=%~dp0python;%PATH%"
python "%~dp0serve\server.py" --solid-model "%PIXAL3D%" --solid-eyes "%PIXAL3D_EYES%" --solid-shape "%PIXAL3D_SHAPE%" --solid-colour "%PIXAL3D_COLOUR%" --solid-cutter "%BIREFNET%" --open %*
if errorlevel 1 pause
