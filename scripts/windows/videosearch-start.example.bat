@echo off
setlocal
rem Template for the Windows start shortcut. Prefer `videosearch shortcut`, which fills
rem in these values for you. To edit by hand, copy this file, replace <distro>, <project>
rem and <config> (Linux paths as seen from WSL), and set the port to match [search] in
rem your config. Do not commit the edited copy.
rem Closing the minimized "Video search service" window stops the service.
set "PORT=8700"
set "READY=http://127.0.0.1:%PORT%/api/status"

curl.exe -s -f -o NUL "%READY%" && goto open

echo Starting the video search service...
start "Video search service" /min wsl.exe -d "<distro>" --cd "<project>" -- "<project>/.venv/bin/videosearch" --config "<config>" serve --port %PORT%

set /a TRIES=0
:wait
curl.exe -s -f -o NUL "%READY%" && goto open
set /a TRIES+=1
if %TRIES% geq 60 goto fail
timeout /t 1 /nobreak >nul
goto wait

:open
start "" "http://localhost:%PORT%/"
exit /b 0

:fail
echo.
echo The video search service did not answer within 60 seconds.
echo Look at the minimized "Video search service" window for the reason.
pause
exit /b 1
