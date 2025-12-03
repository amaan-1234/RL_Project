@echo off
echo ========================================
echo EV Fleet RL System Setup
echo ========================================
echo.

echo [1/4] Installing Python dependencies...
pip install -r requirements.txt

echo.
echo [2/4] Downloading Kaggle datasets...
powershell -ExecutionPolicy Bypass -File scripts/download_data.ps1

echo.
echo [3/4] Processing data...
python features/build_sessions.py
python features/price_signal.py

echo.
echo [4/4] Setup complete!
echo.
echo To launch Streamlit dashboard:
echo   streamlit run app.py
echo.
echo To train the SAC agent:
echo   python training/train_sac.py
echo.

pause

