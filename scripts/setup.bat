@echo off
echo [1/3] Creating virtual environment...
python -m venv .venv
call .venv\Scripts\activate.bat

echo [2/3] Installing dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

echo [3/3] Creating .env from .env.example if missing...
if not exist .env copy .env.example .env

echo Setup complete!
