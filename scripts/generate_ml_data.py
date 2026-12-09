"""Regenerate all synthetic CSVs in mldemo/data (deterministic)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mldemo.datagen import generate_all

if __name__ == "__main__":
    for k, v in generate_all().items():
        print(f"{k:24s} rows={len(v):6d} cols={v.shape[1]}")
