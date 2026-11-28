@echo off
REM Pushes refreshed ratings + models (after a Cricsheet import or refit) to the cloud VM and
REM restarts its recorder -- only if they changed, and never within 60 min of an eligible
REM start (scripts/cloud_deploy.py push-models --if-changed). Run daily by the
REM "TheInsideEdge_Cloud_Push_Models" scheduled task.
cd /d "%~dp0.."
set "PYTHON_EXE=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=py"
if not exist "logs" mkdir "logs"
echo [%DATE% %TIME%] push-models >> "logs\cloud_push.log"
"%PYTHON_EXE%" -u scripts\cloud_deploy.py push-models --if-changed >> "logs\cloud_push.log" 2>&1
