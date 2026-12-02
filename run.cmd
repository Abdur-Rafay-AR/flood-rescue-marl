@echo off
setlocal enabledelayedexpansion
title Multi-Agent Flood Rescue Swarm - MARL Project

:: Change directory to where this script resides
cd /d "%~dp0"

:: Set Matplotlib temp directory to avoid Windows permission issues
if not exist "%TEMP%\flood_rescue_mpl" mkdir "%TEMP%\flood_rescue_mpl"
set "MPLCONFIGDIR=%TEMP%\flood_rescue_mpl"

:: --------------------------------------------------------------------
:: 1. Check Python Installation
:: --------------------------------------------------------------------
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo ======================================================================
    echo [ERROR] Python was not found in your system PATH!
    echo Please install Python 3.10+ from https://www.python.org/
    echo Make sure to check "Add Python to PATH" during installation.
    echo ======================================================================
    pause
    exit /b 1
)

:: --------------------------------------------------------------------
:: 2. Activate Virtual Environment (venv or .venv) if present
:: --------------------------------------------------------------------
if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
) else if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

:: --------------------------------------------------------------------
:: 3. Automatic Dependency Verification & Setup
:: --------------------------------------------------------------------
python -c "import gymnasium, pettingzoo, supersuit, stable_baselines3, pygame, torch, matplotlib, imageio" >nul 2>&1
if errorlevel 1 (
    echo ======================================================================
    echo  [Setup] Missing project dependencies detected.
    echo ======================================================================
    
    if not exist "venv\Scripts\activate.bat" (
        if not exist ".venv\Scripts\activate.bat" (
            echo  Creating Python virtual environment in venv...
            python -m venv venv
            if exist "venv\Scripts\activate.bat" (
                call "venv\Scripts\activate.bat"
                echo  [OK] Virtual environment created and activated.
            )
        )
    )

    echo  Installing dependencies from requirements.txt...
    echo  (PettingZoo, Gymnasium, SuperSuit, Stable-Baselines3, PyTorch, Pygame)
    echo ======================================================================
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo.
        echo [ERROR] Failed to install dependencies. Check your internet connection.
        pause
    ) else (
        echo [OK] All dependencies successfully installed!
        echo.
    )
)

:: --------------------------------------------------------------------
:: 4. Direct Command-Line Arguments Handler
:: --------------------------------------------------------------------
if /i "%~1"=="gui" goto opt_gui
if /i "%~1"=="demo" goto opt_gui
if /i "%~1"=="gui-heuristic" goto opt_gui_heuristic
if /i "%~1"=="gui-full-obs" goto opt_gui_full_obs
if /i "%~1"=="train" goto opt_train
if /i "%~1"=="eval" goto opt_eval
if /i "%~1"=="record" goto opt_record
if /i "%~1"=="install" goto opt_install

:: --------------------------------------------------------------------
:: 5. Interactive Menu
:: --------------------------------------------------------------------
:menu
cls
echo ======================================================================
echo       MULTI-AGENT FLOOD RESCUE SWARM - REINFORCEMENT LEARNING (MARL)  
echo ======================================================================
if not "%VIRTUAL_ENV%"=="" (
    echo  Active Python: %VIRTUAL_ENV%
) else (
    echo  Active Python: System Python (All dependencies verified)
)
echo.
echo  Please select an option to execute:
echo.
echo   [1] Watch Trained PPO Rescue Swarm in Pygame GUI (render.py --model)
echo   [2] Watch Coordinated Heuristic Policy in Pygame GUI (render.py)
echo   [3] Watch Swarm with Full Observability View (render.py --full-obs)
echo   [4] Train Multi-Agent PPO Policy (train.py - 250,000 steps)
echo   [5] Run All 3 Ablation Experiments ^& Generate Charts (evaluate.py)
echo   [6] Record Trained Episode as High-Res GIF (render.py --record)
echo   [7] Re-install / Verify Dependencies (requirements.txt)
echo   [8] Exit
echo.
echo ======================================================================
set "choice="
set /p choice="Enter choice [1-8]: "
if "%choice%"=="" goto menu

if "%choice%"=="1" goto opt_gui
if "%choice%"=="2" goto opt_gui_heuristic
if "%choice%"=="3" goto opt_gui_full_obs
if "%choice%"=="4" goto opt_train
if "%choice%"=="5" goto opt_eval
if "%choice%"=="6" goto opt_record
if "%choice%"=="7" goto opt_install
if "%choice%"=="8" goto end

echo Invalid option selected.
ping 127.0.0.1 -n 2 >nul
goto menu

:opt_gui
cls
echo ======================================================================
echo Starting Pygame GUI with Trained PPO Multi-Agent Policy...
echo.
echo CONTROLS:
echo   [SPACE]    Pause / Resume
echo   [N / .]    Single-Step Forward (inspect step-by-step)
echo   [- / +]    Slow Down / Speed Up (0.12x to 4.0x)
echo   [R]        Reset / Next Episode
echo   [O]        Toggle Fog of War (Partial vs Full view)
echo   [S]        Toggle Sensor Radar Rings
echo   [T]        Toggle Drone Path Trails
echo   [ESC / Q]  Quit Visualizer
echo ======================================================================
if exist "models\ppo_flood_rescue.zip" (
    python render.py --model models\ppo_flood_rescue.zip
) else (
    echo [WARNING] Trained model 'models\ppo_flood_rescue.zip' not found.
    echo Running with intelligent coordinated heuristic policy instead...
    echo.
    python render.py
)
echo.
pause
goto menu

:opt_gui_heuristic
cls
echo ======================================================================
echo Starting Pygame GUI with Coordinated Heuristic Rescue Policy...
echo Controls: [SPACE] Pause, [R] Reset, [O] Fog, [S] Radar, [ESC/Q] Quit
echo ======================================================================
python render.py
echo.
pause
goto menu

:opt_gui_full_obs
cls
echo ======================================================================
echo Starting Pygame GUI with Full Observability View...
echo Controls: [SPACE] Pause, [R] Reset, [O] Fog, [S] Radar, [ESC/Q] Quit
echo ======================================================================
if exist "models\ppo_flood_rescue.zip" (
    python render.py --model models\ppo_flood_rescue.zip --full-obs
) else (
    python render.py --full-obs
)
echo.
pause
goto menu

:opt_train
cls
echo ======================================================================
echo Training Multi-Agent PPO Policy (Stable-Baselines3 + SuperSuit)...
echo Target: 250,000 timesteps across 4 parallel environments
echo ======================================================================
python train.py --timesteps 250000 --num-vec-envs 4 --save-path models\ppo_flood_rescue.zip
echo.
echo Training complete! Model saved to models\ppo_flood_rescue.zip
echo Reward curve plot saved to results\training_reward_curve.png
echo.
pause
goto menu

:opt_eval
cls
echo ======================================================================
echo Running All 3 Ablation Experiments (20 episodes per condition)...
echo 1. Single Agent vs 3-Agent Team
echo 2. Full Observability vs Partial Observability (Radius 4)
echo 3. Varying Water Rise Rates (Slow / Medium / Fast)
echo ======================================================================
if exist "models\ppo_flood_rescue.zip" (
    python evaluate.py --episodes 20 --model models\ppo_flood_rescue.zip --out-dir results
) else (
    python evaluate.py --episodes 20 --out-dir results
)
echo.
echo Evaluation complete!
echo Generated plots and tables are saved in the 'results/' folder:
echo   - results\ablation_1_agent_count.png
echo   - results\ablation_2_observability.png
echo   - results\ablation_3_rise_rate.png
echo   - results\ablation_summary.png
echo   - results\ablation_tables.md
echo.
pause
goto menu

:opt_record
cls
echo ======================================================================
echo Recording Trained Episode to High-Resolution Animated GIF...
echo Output: results\trained_episode.gif
echo ======================================================================
if exist "models\ppo_flood_rescue.zip" (
    python render.py --model models\ppo_flood_rescue.zip --record results\trained_episode.gif --episodes 1
) else (
    python render.py --record results\trained_episode.gif --episodes 1
)
echo.
echo Recording saved to results\trained_episode.gif!
echo.
pause
goto menu

:opt_install
cls
echo ======================================================================
echo Installing / Updating Project Dependencies...
echo ======================================================================
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Dependencies updated!
echo.
pause
goto menu

:end
exit /b 0
