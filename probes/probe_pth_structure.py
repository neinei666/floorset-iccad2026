from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
﻿import torch, os, glob
f = str(_PROJ / "FloorSet" / "LiteTensorDataTest" / "config_21" / "litedata_1.pth")
l = str(_PROJ / "FloorSet" / "LiteTensorDataTest" / "config_21" / "litelabel_1.pth")
print("input file size KB:", round(os.path.getsize(f)/1024))
print("label file size KB:", round(os.path.getsize(l)/1024))
d = torch.load(f)
print("type:", type(d), "len:", len(d))
print("layout0 len:", len(d[0]))
for k, t in enumerate(d[0]):
    print(f"  part{k} type={type(t).__name__} shape={tuple(t.shape)} dtype={t.dtype}")
lab = torch.load(l)
print("label type:", type(lab), "len:", len(lab), "layout0 len:", len(lab[0]))
for k, t in enumerate(lab[0]):
    print(f"  label part{k} type={type(t).__name__} shape={tuple(t.shape)} dtype={t.dtype}")
print("metrics:", [round(float(x),3) for x in lab[0][0]])
print("polygon[0] head:", lab[0][1][0][:4].tolist())
print()
print("config dirs:", len(glob.glob(str(_PROJ / "FloorSet" / "LiteTensorDataTest" / "config_*"))))
print("files per dir:", len(glob.glob(str(_PROJ / "FloorSet" / "LiteTensorDataTest" / "config_21" / "*"))))
