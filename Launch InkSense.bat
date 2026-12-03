@echo off
setlocal
cd /d "%~dp0" || exit /b 1

set "API=http://127.0.0.1:8000/api/health"
set "STUDIO=http://localhost:5173"
set "API_MARKER=inksense-recognition-v5.2"
set "STUDIO_MARKER=<title>InkSense Studio Edition</title>"

call :probe 8000 "%API%" "%API_MARKER%"
if errorlevel 2 goto :BackendBlocked
set "BACKEND_STATE=%errorlevel%"

call :probe 5173 "%STUDIO%/" "%STUDIO_MARKER%"
if errorlevel 2 goto :FrontendBlocked
set "FRONTEND_STATE=%errorlevel%"

if "%BACKEND_STATE%"=="1" if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv\Scripts\python.exe. Set up the Python environment using README.md.
    goto :Failed
)
if "%FRONTEND_STATE%"=="1" (
    where npm.cmd >nul 2>&1
    if errorlevel 1 (
        echo npm.cmd was not found. Install Node.js and reopen the launcher.
        goto :Failed
    )
    if not exist "frontend\node_modules\.bin\vite.cmd" (
        echo Frontend dependencies are missing. Run npm.cmd --prefix frontend ci from this folder.
        goto :Failed
    )
)

if "%BACKEND_STATE%"=="1" (
    echo Starting the InkSense API...
    start "InkSense API" "%~dp0.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
) else (
    echo InkSense API is already running.
)
if "%FRONTEND_STATE%"=="1" (
    echo Starting the InkSense frontend...
    start "InkSense Frontend" /d "%~dp0frontend" cmd.exe /k npm.cmd run dev -- --host localhost --port 5173
) else (
    echo InkSense frontend is already running.
)

echo Waiting for the studio and API...
set "INKSENSE_URL=%STUDIO%"
set "INKSENSE_MARKER=%STUDIO_MARKER%"
set "INKSENSE_API_MARKER=%API_MARKER%"
powershell.exe -NoProfile -NonInteractive -Command ^
    "$end = (Get-Date).AddSeconds(60); do { try { $ui = Invoke-WebRequest -UseBasicParsing -Uri ($env:INKSENSE_URL + '/') -TimeoutSec 2; $api = Invoke-WebRequest -UseBasicParsing -Uri ($env:INKSENSE_URL + '/api/health') -TimeoutSec 2; if ($ui.Content.Contains($env:INKSENSE_MARKER) -and $api.Content.Contains($env:INKSENSE_API_MARKER)) { exit 0 } } catch {}; Start-Sleep -Milliseconds 500 } while ((Get-Date) -lt $end); exit 1"
if errorlevel 1 (
    echo InkSense did not become ready. Check the API and frontend console windows for errors.
    goto :Failed
)
start "" "%STUDIO%/"
exit /b 0

:probe
rem Return 0 for an InkSense response, 1 for a free port, or 2 for a conflict.
set "INKSENSE_PROBE_PORT=%~1"
set "INKSENSE_PROBE_URL=%~2"
set "INKSENSE_PROBE_MARKER=%~3"
powershell.exe -NoProfile -NonInteractive -Command ^
    "$port = [int]$env:INKSENSE_PROBE_PORT; $listeners = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners(); if ($listeners.Port -notcontains $port) { exit 1 }; try { $response = Invoke-WebRequest -UseBasicParsing -Uri $env:INKSENSE_PROBE_URL -TimeoutSec 3; if ($response.Content.Contains($env:INKSENSE_PROBE_MARKER)) { exit 0 } } catch {}; exit 2"
exit /b %errorlevel%

:BackendBlocked
echo Port 8000 is occupied by a service that did not respond as the InkSense V5.2 API.
echo Close that service or let it finish starting, then launch InkSense again.
goto :Failed

:FrontendBlocked
echo Port 5173 is occupied by a service that did not respond as the InkSense frontend.
echo Close that service or let it finish starting, then launch InkSense again.
goto :Failed

:Failed
pause
exit /b 1
