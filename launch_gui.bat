@echo off
setlocal
set "SCRIPT_DIR=%~dp0"

if defined CONDA_PREFIX (
    if exist "%CONDA_PREFIX%\python.exe" (
        "%CONDA_PREFIX%\python.exe" "%SCRIPT_DIR%launch_gui.py" %*
        exit /b %ERRORLEVEL%
    )
)

if exist "D:\conda_envs\neurobiology_workflow\python.exe" (
    "D:\conda_envs\neurobiology_workflow\python.exe" "%SCRIPT_DIR%launch_gui.py" %*
    exit /b %ERRORLEVEL%
)

where python >nul 2>nul
if %ERRORLEVEL%==0 (
    python "%SCRIPT_DIR%launch_gui.py" %*
    exit /b %ERRORLEVEL%
)

echo [ERROR] Could not locate Python interpreter. Please activate your Conda environment first.
pause
exit /b 1
