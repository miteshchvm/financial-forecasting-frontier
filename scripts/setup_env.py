"""Check / prepare the local Spark + Hive environment on Windows.

What it does
------------
1. Checks Python, Java (JAVA_HOME), PySpark and the data files.
2. If ``.tools/hadoop/bin/winutils.exe`` is missing, downloads Hadoop's
   Windows helper files (winutils.exe + hadoop.dll, Hadoop 3.3.6 build from
   cdarlint/winutils) so Spark's Hive support can create its metastore on
   Windows.  This is only needed for the Hive layer; without it Spark's Hive
   catalog raises "HADOOP_HOME and hadoop.home.dir are unset".
3. Creates the runtime directories used by the pipeline.

Usage
-----
    python scripts/setup_env.py            # check + download winutils if needed
    python scripts/setup_env.py --check    # check only, do not download
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

WINUTILS_BASE = "https://raw.githubusercontent.com/cdarlint/winutils/master/hadoop-3.3.6/bin"
WINUTILS_FILES = ["winutils.exe", "hadoop.dll"]


def check_java() -> tuple[bool, str]:
    java_home = os.environ.get("JAVA_HOME", "")
    exe = shutil.which("java") or (str(Path(java_home) / "bin" / "java.exe") if java_home else None)
    if not exe or not Path(exe).exists():
        return False, "java not found (set JAVA_HOME; Spark 4.3 needs Java 17+)"
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30)
        ver = (out.stderr or out.stdout).splitlines()[0]
        return True, f"{exe} -> {ver}"
    except Exception as exc:  # pragma: no cover
        return False, f"java check failed: {exc}"


def check_pyspark() -> tuple[bool, str]:
    try:
        import pyspark

        return True, f"pyspark {pyspark.__version__} ({Path(pyspark.__file__).parent})"
    except Exception as exc:  # pragma: no cover
        return False, f"pyspark import failed: {exc}"


def ensure_winutils(check_only: bool) -> bool:
    from config import HADOOP_HOME

    bin_dir = HADOOP_HOME / "bin"
    missing = [f for f in WINUTILS_FILES if not (bin_dir / f).exists()]
    if not missing:
        print(f"[ok] winutils present: {bin_dir}")
        return True
    if check_only:
        print(f"[warn] missing {missing} in {bin_dir}; run without --check to download")
        return False
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name in missing:
        url = f"{WINUTILS_BASE}/{name}"
        dest = bin_dir / name
        print(f"[..] downloading {url} -> {dest}")
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"[ok] {name}: {dest.stat().st_size:,} bytes")
        except Exception as exc:  # pragma: no cover
            print(f"[fail] could not download {name}: {exc}")
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only check, never download")
    args = parser.parse_args()

    from config import (
        DATA_DIR, HIVE_METASTORE_DIR, HIVE_WAREHOUSE, RUNTIME_DIR, SPARK_TMP, CHECKPOINT_DIR,
    )

    ok = True
    print(f"python : {sys.version.split()[0]} ({sys.executable})")
    for name, fn in [("java", check_java), ("pyspark", check_pyspark)]:
        good, msg = fn()
        print(f"[{'ok' if good else 'fail'}] {name}: {msg}")
        ok &= good

    for f in ["bank.csv", "bank-full.csv", "bank-names.txt"]:
        p = DATA_DIR / f
        exists = p.exists()
        print(f"[{'ok' if exists else 'fail'}] data/{f}" + (f" ({p.stat().st_size:,} bytes)" if exists else ""))
        ok &= exists

    for d in [RUNTIME_DIR, SPARK_TMP, CHECKPOINT_DIR, HIVE_METASTORE_DIR, HIVE_WAREHOUSE]:
        d.mkdir(parents=True, exist_ok=True)
    print(f"[ok] runtime directories under {RUNTIME_DIR}")

    if not ensure_winutils(args.check):
        ok = False
        print("     (Hive support needs winutils on Windows; without it use a Linux/macOS host or run without Hive.)")

    print("\nEnvironment ready." if ok else "\nEnvironment NOT ready: see messages above.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
