#!/usr/bin/env python
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASE_MAP = {
    "qsf_lpf_hx_clean": ROOT / "cases" / "case_qsf_lpf_hx_clean.py",
    "qsf_lpf_hx_outlier": ROOT / "cases" / "case_qsf_lpf_hx_outlier.py",
    "qsf_lpf_hx3_clean": ROOT / "cases" / "case_qsf_lpf_hx3_clean.py",
    "qsf_lpf_hx3_outlier": ROOT / "cases" / "case_qsf_lpf_hx3_outlier.py",
    "lenkf_hx_clean": ROOT / "cases" / "case_lenkf_hx_clean.py",
    "lenkf_hx_outlier": ROOT / "cases" / "case_lenkf_hx_outlier.py",
    "lenkf_hx3_clean": ROOT / "cases" / "case_lenkf_hx3_clean.py",
    "lenkf_hx3_outlier": ROOT / "cases" / "case_lenkf_hx3_outlier.py",
}

parser = argparse.ArgumentParser(description="Run one public manuscript case script.")
parser.add_argument("case", choices=sorted(CASE_MAP))
parser.add_argument("--python", default=sys.executable)
args = parser.parse_args()
subprocess.run([args.python, str(CASE_MAP[args.case])], check=True, cwd=str(ROOT))
