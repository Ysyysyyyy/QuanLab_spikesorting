@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
set "TARGET_ENV=neurobiology_workflow"
if defined INVIVO_CONDA_ENV set "TARGET_ENV=%INVIVO_CONDA_ENV%"
set "PY_EXE="

rem 1. Explicit user override via INVIVO_PYTHON
if defined INVIVO_PYTHON (
    if exist "%INVIVO_PYTHON%" (
        set "PY_EXE=%INVIVO_PYTHON%"
        goto :run_python
    )
)

rem 2. Currently active Conda or venv environment
if defined CONDA_PREFIX (
    if exist "%CONDA_PREFIX%\python.exe" (
        set "PY_EXE=%CONDA_PREFIX%\python.exe"
        goto :run_python
    )
)
if defined VIRTUAL_ENV (
    if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
        set "PY_EXE=%VIRTUAL_ENV%\Scripts\python.exe"
        goto :run_python
    )
)

rem 3. Local project virtual environments (.venv / venv)
for %%D in ("%SCRIPT_DIR%.venv" "%SCRIPT_DIR%venv" "%SCRIPT_DIR%..\.venv" "%SCRIPT_DIR%..\venv") do (
    if exist "%%~D\Scripts\python.exe" (
        set "PY_EXE=%%~D\Scripts\python.exe"
        goto :run_python
    )
)

rem 4a. Universal Conda discovery via ~/.conda/environments.txt (handles custom envs_dirs on any drive)
if exist "%USERPROFILE%\.conda\environments.txt" (
    for /f "usebackq delims=" %%E in ("%USERPROFILE%\.conda\environments.txt") do (
        if not "%%~E"=="" (
            if /I "%%~nxE"=="%TARGET_ENV%" (
                if exist "%%~E\python.exe" (
                    set "PY_EXE=%%~E\python.exe"
                    goto :run_python
                )
            )
        )
    )
)

rem 4b. Standard Conda / Miniconda / Anaconda / Miniforge / Mambaforge roots
for %%R in (
    "%USERPROFILE%\miniconda3"
    "%USERPROFILE%\anaconda3"
    "%USERPROFILE%\miniforge3"
    "%USERPROFILE%\mambaforge"
    "%LOCALAPPDATA%\miniconda3"
    "%LOCALAPPDATA%\anaconda3"
    "%LOCALAPPDATA%\miniforge3"
    "%ProgramData%\miniconda3"
    "%ProgramData%\anaconda3"
) do (
    if exist "%%~R\envs\%TARGET_ENV%\python.exe" (
        set "PY_EXE=%%~R\envs\%TARGET_ENV%\python.exe"
        goto :run_python
    )
)

rem 4c. Query conda info --base if conda CLI is on PATH
where conda >nul 2>nul
if %ERRORLEVEL%==0 (
    for /f "usebackq delims=" %%B in (`conda info --base 2^>nul`) do (
        if exist "%%~B\envs\%TARGET_ENV%\python.exe" (
            set "PY_EXE=%%~B\envs\%TARGET_ENV%\python.exe"
            goto :run_python
        )
    )
)

rem 5. System python on PATH (skipping Microsoft Store WindowsApps stub)
for /f "delims=" %%P in ('where python 2^>nul') do (
    echo "%%~P" | find /I "WindowsApps" >nul
    if errorlevel 1 (
        if exist "%%~P" (
            set "PY_EXE=%%~P"
            goto :run_python
        )
    )
)

rem 6. Fallback to Python Launcher (py -3)
where py >nul 2>nul
if %ERRORLEVEL%==0 (
    py -3 "%SCRIPT_DIR%scripts\launch_gui.py" %*
    set "EXIT_CODE=%ERRORLEVEL%"
    if not "%EXIT_CODE%"=="0" pause
    exit /b %EXIT_CODE%
)

echo.
echo [ERROR] Could not locate Python or Conda environment "%TARGET_ENV%".
echo Please do one of the following:
echo   1. Activate your Conda environment first, then run launch_gui.bat
echo   2. Or create the environment from environment.yml: conda env create -f environment.yml
echo   3. Or set INVIVO_CONDA_ENV=your_env_name  or  INVIVO_PYTHON=C:\path\to\python.exe
echo.
pause
exit /b 1

:run_python
for %%F in ("!PY_EXE!") do set "PY_DIR=%%~dpF"
if "%PY_DIR:~-1%"=="\" set "PY_DIR=%PY_DIR:~0,-1%"
if exist "!PY_DIR!\Library\bin" (
    set "CONDA_PREFIX=!PY_DIR!"
    set "PATH=!PY_DIR!;!PY_DIR!\Library\mingw-w64\bin;!PY_DIR!\Library\usr\bin;!PY_DIR!\Library\bin;!PY_DIR!\Scripts;!PATH!"
)

"!PY_EXE!" "%SCRIPT_DIR%scripts\launch_gui.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] GUI exited with code %EXIT_CODE% using "!PY_EXE!".
    pause
)
exit /b %EXIT_CODE%
