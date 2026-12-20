"""Short version of the progressive search using its first two schedules."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v13


class BalancedProgressive(v13.Progressive):
    plan_count = 2
