@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === 깃허브 첫 업로드: phenom0311/heavy_is_the_chovy ===
where git >nul 2>nul || (echo Git이 설치되어 있지 않습니다. https://git-scm.com 에서 설치 후 다시 실행하세요. & pause & exit /b 1)
if not exist ".git" git init -b main
git add .
echo.
echo --- 올라갈 파일 목록 (.venv / models / .cache / face_landmarker.task / zip 이 없어야 정상) ---
git status --short
echo.
set /p OK=위 목록이 맞으면 y 입력 후 Enter: 
if /i not "%OK%"=="y" (echo 취소했습니다. & pause & exit /b 0)
git commit -m "초기 구조: 공간 스캔·시선 추적·웹 데모, 팀 규칙(AGENTS/CONTRIBUTING/contracts)"
git remote get-url origin >nul 2>nul || git remote add origin https://github.com/phenom0311/heavy_is_the_chovy.git
git push -u origin main
echo.
echo 완료되면 https://github.com/phenom0311/heavy_is_the_chovy 에서 확인하세요.
pause
