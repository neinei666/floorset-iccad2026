"""Build the small native search library before invoking run_eval.py."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    src = Path(__file__).resolve().parent / "optimizers" / "row_search.cpp"
    cc = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("cl")
    if not cc:
        raise SystemExit("Install a C++17 compiler (GCC, Clang or MSVC) or set CXX to its path.")
    if sys.platform == "win32":
        lib = src.with_suffix(".dll")
    elif sys.platform == "darwin":
        lib = src.with_suffix(".dylib")
    else:
        lib = src.with_suffix(".so")
    if Path(cc).stem.lower() == "cl":
        args = [
            "/std:c++17",
            "/O2",
            "/LD",
            "/EHsc",
            "/fp:precise",
            str(src),
            "/link",
            "/EXPORT:search_rows",
            "/EXPORT:search_rows_fast",
            "/EXPORT:search_rows_v11",
            "/EXPORT:search_rows_alt",
            "/EXPORT:search_rows_dense",
            "/EXPORT:search_rows_groups",
            "/EXPORT:search_rows_anchor",
            "/EXPORT:search_rows_wire",
            "/OUT:" + str(lib),
        ]
    else:
        mode = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        args = ["-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", mode, str(src), "-o", str(lib)]
    subprocess.run([cc, *args], check=True, cwd=src.parent)
    print(f"Built {lib.name} for {platform.system()} {platform.machine()}.")


if __name__ == "__main__":
    main()
