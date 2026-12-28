@echo off
setlocal
cd /d "%~dp0"
docker compose up -d --no-build --pull never --wait
if errorlevel 1 (
  echo Start Docker Desktop and check the setup instructions in demo\README.md.
  echo First-time setup requires docker compose up -d --build --wait
  pause
  exit /b 1
)
if not defined DEMO_PORT set DEMO_PORT=3000
start "" "http://127.0.0.1:%DEMO_PORT%"
