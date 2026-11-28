#!/usr/bin/env python3
"""Interactive entry point:  python run.py        (asks for your datasets, runs everything, opens the dashboard)
                              python run.py --demo (synthetic data, no datasets needed)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from zsc.launcher import main

if __name__ == "__main__":
    raise SystemExit(main())
