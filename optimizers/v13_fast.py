"""Short version of the progressive search using just its first schedule."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v13


class ShortProgressive(v13.Progressive):
    plan_count = 1
