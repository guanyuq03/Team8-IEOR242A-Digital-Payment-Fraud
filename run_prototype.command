#!/bin/bash
# Double-click this file to start the Payment Risk Decision Lab prototype.
# First run: creates a private Python environment in .venv (1-3 minutes). Later runs start in seconds.
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 was not found. Install Python from https://www.python.org/downloads/ and double-click this file again."
  read -r -p "Press Enter to close."; exit 1
fi
if [ ! -x .venv/bin/streamlit ]; then
  echo "First run: installing the packages the prototype needs..."
  python3 -m venv .venv && .venv/bin/python -m pip install --quiet --upgrade pip \
    && .venv/bin/python -m pip install --quiet "streamlit>=1.50" pandas numpy matplotlib \
    || { echo "Installation failed. Copy the messages above and send them to Claude."; read -r -p "Press Enter to close."; exit 1; }
fi
echo "Starting the prototype. A browser tab will open. Close this window to stop it."
.venv/bin/streamlit run app.py
