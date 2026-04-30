"""
main.py  –  Entry point
Run this ONCE to generate data + train models, then run app.py for the dashboard.

Usage:
    python main.py          # generate data + train
    python app.py           # start web dashboard
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from generate_data import generate
from train_model   import run as train

if __name__ == "__main__":
    print("=" * 55)
    print("  CREDIT CARD FRAUD DETECTION – SETUP & TRAINING")
    print("=" * 55)
    generate()
    train()
    print("=" * 55)
    print("  ✅  All done!")
    print("  Run:  python app.py")
    print("  Open: http://127.0.0.1:5000")
    print("=" * 55)
