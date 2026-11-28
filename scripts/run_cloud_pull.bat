@echo off
REM Copies the cloud VM's betting state (ledger, decisions log, period registry, odds DB) to
REM this laptop for the dashboard -- scripts/cloud_deploy.py pull. Run every 30 min by the
REM "TheInsideEdge_Cloud_Pull" scheduled task. The VM is the only writer; this is a mirror.
cd /d "%~dp0.."
set "PYTHON_EXE=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=py"
if not exist "logs" mkdir "logs"
echo [%DATE% %TIME%] pull >> "logs\cloud_pull.log"
"%PYTHON_EXE%" -u scripts\cloud_deploy.py pull >> "logs\cloud_pull.log" 2>&1
