#!/usr/bin/env python
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "examples" / "paper_outputs"
OUTDIR = ROOT / "examples" / "expected_outputs"
SCRIPT = ROOT / "analysis" / "analyze_excel_results.py"

cmd = [sys.executable, str(SCRIPT), "--input", str(INPUT), "--recursive", "--outdir", str(OUTDIR)]
print("Running quick test:", " ".join(cmd))
subprocess.run(cmd, check=True)
print(f"Quick test completed. Results written to: {OUTDIR}")
