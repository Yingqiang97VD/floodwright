@echo off
rem Opens the floodwright window: a case from start to finish, step by step. Double-click, or:
rem   floodwright_gui.bat path\to\case.json
rem With no case given it opens the last case used (none the first time: use New case or Open case).
rem The "floodwright" conda environment is looked for in Miniforge, Anaconda and Miniconda, per user and for all users.
set ENVD=
for %%D in ("%LOCALAPPDATA%\miniforge3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%ProgramData%\miniforge3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
  if not defined ENVD if exist "%%~D\envs\floodwright\pythonw.exe" set "ENVD=%%~D\envs\floodwright"
)
if not defined ENVD (
  echo The conda environment "floodwright" was not found. See README.md, "Install".
  pause
  exit /b 1
)
set PATH=%ENVD%\Library\bin;%ENVD%;%PATH%
set GDAL_DATA=%ENVD%\Library\share\gdal
set PROJ_DATA=%ENVD%\Library\share\proj
set PYTHONPATH=%~dp0;%PYTHONPATH%
if "%~1"=="" (
  start "" "%ENVD%\pythonw.exe" -W ignore -m floodwright gui
) else (
  start "" "%ENVD%\pythonw.exe" -W ignore -m floodwright gui "%~f1"
)
