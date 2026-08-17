import os
import pathlib
import sys

# Ensure the project package directory is importable and used as the working directory.
ROOT = pathlib.Path(__file__).resolve().parent
PROJECT_DIR = ROOT / "ai-study-assistant"

sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))

from app import app

if __name__ == "__main__":
    app.run(debug=True, port=5000)
