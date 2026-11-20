from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
﻿import sys, os
ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "iccad2026contest"))
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest
ds = FloorplanDatasetLiteTest("../")
print("len", len(ds))
for i in (0, 1, 99):
    print(i, os.path.relpath(ds.all_input_files[i], ROOT))
s = ds[99]
area = s["input"][0]
print("case99 n =", int((area != -1).sum()))
