@echo off
cd /d "%~dp0..\.."
call env.bat
python analysis\eyeview_benchmark.py --side-assist > "%~dp0bench_B.txt" 2>&1
python analysis\eyeview_benchmark.py --sample board2z_12.mp4 --side-assist > "%~dp0bench_A.txt" 2>&1
echo done> "%~dp0bench_done.txt"
