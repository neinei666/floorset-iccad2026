"""Shorter pipeline: a single alternative orientation and one linear program."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v12


class FastPortfolio(v12.Portfolio):
    quick = True
