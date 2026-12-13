@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/5] 원격 최신 받기
git fetch origin || goto :conflict
echo MERGE CONFLICT - send the list below to Claude
git status --short
pause
goto :eof
:err
echo [2/5] 지금까지 작업을 새 브랜치 integrate/all 로 (작업 파일은 그대로 따라옴)
git switch -c integrate/all 2>nul || git switch integrate/all || goto :conflict
echo MERGE CONFLICT - send the list below to Claude
git status --short
pause
goto :eof
:err
git add -A
echo.
echo ---- 커밋될 파일 (models, .venv, runtime, 엑셀, 시연영상 출력은 .gitignore로 제외됨) ----
git status --short
echo.
set /p OK=위 목록으로 커밋할까요? (y/n): 
if /i not "%OK%"=="y" goto :eof
echo [3/5] 커밋
git commit -m "[gaze][scan][common] 다중 카메라·영상 시선 분석, 공간 스캔 정확도(여러 장 VGGT·구역 분할), 시선 뷰어·시연 페이지" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01Uia1djrcrqlv6skxrkqgay" || goto :conflict
echo MERGE CONFLICT - send the list below to Claude
git status --short
pause
goto :eof
:err
echo [4/5] 웹 담당이 main에 올린 것 합치기
git merge --no-edit origin/main
if errorlevel 1 goto :conflict
echo [5/5] 올리기
git push -u origin integrate/all || goto :conflict
echo MERGE CONFLICT - send the list below to Claude
git status --short
pause
goto :eof
:err
echo.
echo 완료: GitHub에 integrate/all 브랜치가 올라갔습니다.
pause
goto :eof
:conflict
echo MERGE CONFLICT - send the list below to Claude
git status --short
pause
goto :eof
:err
echo 오류가 났습니다. 위 메시지를 Claude에게 보내주세요.
pause
