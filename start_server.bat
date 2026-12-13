@echo off
setlocal

set "FXSERVER_DIR=D:\Tools\FXServer-Enhanced\cfx-server_win_x64"
set "FXSERVER_EXE=%FXSERVER_DIR%\cfx-server.exe"
set "TXADMIN_URL=http://localhost:40120"

if not exist "%FXSERVER_EXE%" (
    echo [ERROR] FXServer not found: %FXSERVER_EXE%
    pause
    exit /b 1
)

tasklist /FI "IMAGENAME eq cfx-server.exe" 2>nul | find /I "cfx-server.exe" >nul
if %errorlevel%==0 (
    echo [FaceForge] cfx-server.exe is already running. Opening txAdmin...
    start "" "%TXADMIN_URL%"
    exit /b 0
)

echo [FaceForge] Starting local FXServer (txAdmin)...
start "FaceForge FXServer" /D "%FXSERVER_DIR%" "%FXSERVER_EXE%"

timeout /t 3 /nobreak >nul
start "" "%TXADMIN_URL%"

endlocal
exit /b 0
