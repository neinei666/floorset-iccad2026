from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
﻿import sys
sys.path.insert(0, str(_PROJ / "work"))
from sp import decode_sp, bbox

# pinwheel: A top-left, B top-right, C bottom-right, D bottom-left (4 unit blocks)
# relations: left: A->B, A->C, D->B, D->C ; below: D->A, C->B
gp = [3, 0, 2, 1]   # D, A, C, B
gm = [0, 3, 1, 2]   # A, D, B, C
w = [1.0, 1.0, 1.0, 1.0]
x, y = decode_sp(gp, gm, w, w)
print("pinwheel decode:", [(round(x[i],2), round(y[i],2)) for i in range(4)])
print("bbox", bbox(x, y, w, w), "density", 4 / (bbox(x, y, w, w)[0]*bbox(x, y, w, w)[1]))

# 2x2 grid: A left of B, A below C, C left of D, B below D
gp2 = [0, 2, 1, 3]   # A, C, B, D
gm2 = [2, 0, 3, 1]   # C, A, D, B
x2, y2 = decode_sp(gp2, gm2, w, w)
print("2x2 decode:", [(round(x2[i],2), round(y2[i],2)) for i in range(4)])
