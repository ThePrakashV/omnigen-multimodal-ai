@echo off
rem Phase 28D: start OmniGen on Windows.
rem   start_omnigen.cmd         start (builds the frontend only the first time)
rem   start_omnigen.cmd build   build the frontend again (after git pull)
setlocal
cd /d "%~dp0"

echo [1/4] Docker: PostgreSQL and Redis
pushd backend
docker compose up -d
if errorlevel 1 goto docker_failed
popd

curl -s -o nul http://127.0.0.1:11434/api/tags
if errorlevel 1 echo WARNING: Ollama run aagala. Chat velai seiyaadhu.

echo [2/4] Backend
curl -s -o nul http://127.0.0.1:8000/api/v1/health
if not errorlevel 1 goto frontend
pushd backend
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if exist ..\venv\Scripts\activate.bat call ..\venv\Scripts\activate.bat
start "OmniGen backend" cmd /k python -m uvicorn src.main:app --host 127.0.0.1 --port 8000
popd

:frontend
echo [3/4] Frontend
curl -s -o nul http://localhost:3000
if not errorlevel 1 goto open_browser
pushd frontend
if /i "%~1"=="build" goto build
if exist .next\BUILD_ID goto serve
:build
call npm run build
if errorlevel 1 goto build_failed
:serve
start "OmniGen frontend" cmd /k npm run start
popd

:open_browser
echo [4/4] Frontend-kaaga wait...
set tries=0
:wait
curl -s -o nul http://localhost:3000
if not errorlevel 1 goto ready
set /a tries+=1
if %tries% geq 60 goto not_ready
timeout /t 2 /nobreak >nul
goto wait

:ready
start "" http://localhost:3000
echo OmniGen ready. Niruthanum-na "OmniGen backend" and "OmniGen frontend" windows-a close pannunga.
exit /b 0

:docker_failed
popd
echo ERROR: docker compose fail. Docker Desktop open panni thirumba try pannunga.
pause
exit /b 1

:build_failed
popd
echo ERROR: npm run build fail aachu. Mela irukkira error-a paarunga.
pause
exit /b 1

:not_ready
echo ERROR: http://localhost:3000 varala. "OmniGen frontend" window-la error paarunga.
pause
exit /b 1