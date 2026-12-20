"""FloorSet v11_fast: edge stacking and local geometric refinement."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v10_rows as rows


class RefinedRows(rows.RowSearchOptimizer):
    symbol = "search_rows_fast"
