@echo off
REM Windows 一键运行脚本（fix4: 补充 .bat 支持）
REM 用法: 双击运行 或 在命令行执行 scripts\run.bat

cd /d "%~dp0\.."

echo =====================================
echo   PU Learning under Covariate Shift
echo   PRCV Experiment Suite (Windows)
echo =====================================

echo [1/4] Main comparison (30 epochs)...
python main.py --mode all --epochs 30 --lambda_align 0.1 --prior 0.4 --seed 42 --output_dir outputs\exp_main
if errorlevel 1 goto :error

echo [2/4] Ablation study...
python main.py --mode ablation --epochs 30 --seed 42 --output_dir outputs\ablation
if errorlevel 1 goto :error

echo [3/4] Multi-seed stability...
python main.py --mode all --epochs 30 --multi_seed --output_dir outputs\multi_seed
if errorlevel 1 goto :error

echo [4/4] Shift strength experiment...
python main.py --mode shift_strength --epochs 30 --output_dir outputs\shift_strength
if errorlevel 1 goto :error

echo.
echo All experiments done. Results in outputs\
goto :end

:error
echo ERROR: Experiment failed. Check output above.
exit /b 1

:end
