import os
import sys

import requests

P = {"http": "http://127.0.0.1:7897", "https": "http://127.0.0.1:7897"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "contest_results")
os.makedirs(OUT, exist_ok=True)

FILES = {
    "alpha_result": "1hwEo9sdY3OsBE3KDHEzCHmew5wRCXhXJ",
    "alpha_runtime": "1bo0VBOLZ0yrW8OIKv3vT6gaf3bIb_aZD",
    "beta_report": "19BvzEwQ_6yZMEiQ7SaUfJht5MqP16PH6",
    "beta_leaderboard": "1Wj7Du2lvpm9_fPNpIQqgXeSfANPjbyMu",
    "beta_runtimes": "1NqbQLFai8jJ_l17AMDvEUdNmI1NJ7tpQ",
}

for name, fid in FILES.items():
    url = f"https://drive.google.com/uc?export=download&id={fid}"
    try:
        r = requests.get(url, proxies=P, timeout=120,
                         headers={"User-Agent": "Mozilla/5.0"})
    except Exception as e:  # noqa: BLE001
        print(f"{name}: FAILED {e}")
        continue
    body = r.content
    head = body[:4]
    ext = ".bin"
    if head[:2] == b"PK":
        ext = ".xlsx"
    elif head[:4] == b"%PDF":
        ext = ".pdf"
    elif body[:1].isalpha() or b"," in body[:200]:
        ext = ".csv" if body[:200].count(b",") > 3 else ".txt"
    path = os.path.join(OUT, name + ext)
    with open(path, "wb") as f:
        f.write(body)
    print(f"{name}: {r.status_code} {len(body)} bytes -> {os.path.basename(path)}")
    if ext in (".csv", ".txt"):
        txt = body.decode("utf-8", "replace")
        print("  " + "\n  ".join(txt.splitlines()[:12]))
