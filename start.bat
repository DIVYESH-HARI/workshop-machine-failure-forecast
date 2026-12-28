@echo off
setlocal
cd /d "%~dp0"
title Workshop Machine Failure Forecaster

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.11+ and tick "Add to PATH".
    pause
    exit /b 1
)

echo [1/4] Checking packages...
python -c "import pandas, sklearn, xgboost, streamlit, plotly, pyarrow, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo Installing requirements...
    python -m pip install -r requirements.txt || goto :fail
)

if not exist "data\raw\PdM_telemetry.csv" (
    echo Raw data missing in data\raw. See data\SOURCE_MANIFEST.md for the download links.
    goto :fail
)

echo [2/4] Checking trained model...
if not exist "models\model_bundle.joblib" (
    echo Training model, about 20 seconds...
    python -m src.train || goto :fail
)

echo [3/4] Checking EDA figures...
if not exist "reports\fig1_failures_per_month.png" (
    python -m src.eda || goto :fail
)

echo [4/4] Starting dashboard at http://localhost:8501  (close this window to stop)
start "" cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8501"
python -m streamlit run app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
goto :eof

:fail
echo.
echo Something went wrong. See the message above.
pause
exit /b 1
