"""Dump X_test.npy as a raw float32 row-major binary blob for the C++ bench."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "models"
X = np.load(ROOT / "X_test.npy").astype(np.float32, copy=False)
assert X.flags["C_CONTIGUOUS"]
out = ROOT / "X_test.bin"
out.write_bytes(X.tobytes())
print(f"Wrote {out} shape={X.shape} dtype={X.dtype}")
