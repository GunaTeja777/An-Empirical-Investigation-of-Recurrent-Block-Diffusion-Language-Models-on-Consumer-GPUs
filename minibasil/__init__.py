"""MiniBasil research package."""

import os

# cuBLAS reads this when creating the first handle, before any model is built.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
