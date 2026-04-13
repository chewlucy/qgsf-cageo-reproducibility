#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

TIME_CANDIDATES = {"time", "t"}
TRUTH_PREFIXES = ["RealState_", "True_", "xTrue_", "Truth_", "Real_"]

def _normalize(s: str) -> str:
    return s.strip().lower()

def detect_time_col(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        if _normalize(str(col)) in TIME_CANDIDATES:
            return col
    return None

def detect_truth_prefix(columns):
    cols = list(map(str, columns))
    for prefix in TRUTH_PREFIXES:
        if any(c.startswith(prefix) for c in cols):
            return prefix
    return None

def _sort_cols(cols):
    def key(c: str):
        tail = c.rsplit("_", 1)[-1]
        try:
            return int(tail)
        except ValueError:
            return 10**9
    return sorted(cols, key=key)

def group_method_prefixes(columns, truth_prefix):
    groups = {}
    for c in map(str, columns):
        if truth_prefix and c.startswith(truth_prefix):
            continue
        if "_" not in c:
            continue
        prefix = c.rsplit("_", 1)[0]
        if prefix.lower() in {"time", "t"}:
            continue
        groups.setdefault(prefix, []).append(c)
    return groups

def compute_rmse_from_single_sheet(df: pd.DataFrame):
    time_col = detect_time_col(df)
    truth_prefix = detect_truth_prefix(df.columns)
    if truth_prefix is None:
        raise ValueError("Could not detect truth columns in single-sheet Excel file.")
    truth_cols = _sort_cols([c for c in map(str, df.columns) if c.startswith(truth_prefix)])
    methods = group_method_prefixes(df.columns, truth_prefix)
    summary_rows = []
    curves = []

    truth = df[truth_cols].to_numpy(dtype=float)
    time = df[time_col].to_numpy(dtype=float) if time_col else np.arange(len(df), dtype=float)

    for method, cols in methods.items():
        cols = _sort_cols(cols)
        if len(cols) != len(truth_cols):
            continue
        est = df[cols].to_numpy(dtype=float)
        rmse_t = np.sqrt(np.mean((est - truth) ** 2, axis=1))
        summary_rows.append({
            "method": method,
            "n_steps": len(rmse_t),
            "n_dim": truth.shape[1],
            "mean_rmse": float(np.mean(rmse_t)),
            "max_rmse": float(np.max(rmse_t)),
            "final_rmse": float(rmse_t[-1]),
        })
        curves.append(pd.DataFrame({"time": time, "rmse": rmse_t, "method": method}))
    return pd.DataFrame(summary_rows), pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()

def compute_rmse_from_multi_sheet(xlsx_path: Path):
    xls = pd.ExcelFile(xlsx_path)
    sheets = {s: pd.read_excel(xlsx_path, sheet_name=s) for s in xls.sheet_names}
    truth_sheet = None
    for name in sheets:
        low = name.lower()
        if "true" in low or "truth" in low or "xtrue" in low:
            truth_sheet = name
            break
    if truth_sheet is None:
        raise ValueError("Could not detect truth sheet in multi-sheet Excel file.")
    truth_df = sheets[truth_sheet]
    time_col = detect_time_col(truth_df)
    truth_cols = [c for c in truth_df.columns if c != time_col]
    truth = truth_df[truth_cols].to_numpy(dtype=float)
    time = truth_df[time_col].to_numpy(dtype=float) if time_col else np.arange(len(truth_df), dtype=float)

    summary_rows = []
    curves = []
    for name, df in sheets.items():
        low = name.lower()
        if name == truth_sheet or "obs" in low:
            continue
        cols = [c for c in df.columns if c != detect_time_col(df)]
        if len(cols) != len(truth_cols):
            continue
        est = df[cols].to_numpy(dtype=float)
        rmse_t = np.sqrt(np.mean((est - truth) ** 2, axis=1))
        summary_rows.append({
            "method": name,
            "n_steps": len(rmse_t),
            "n_dim": truth.shape[1],
            "mean_rmse": float(np.mean(rmse_t)),
            "max_rmse": float(np.max(rmse_t)),
            "final_rmse": float(rmse_t[-1]),
        })
        curves.append(pd.DataFrame({"time": time, "rmse": rmse_t, "method": name}))
    return pd.DataFrame(summary_rows), pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()

def analyze_excel_file(xlsx_path: Path):
    xls = pd.ExcelFile(xlsx_path)
    if len(xls.sheet_names) == 1:
        df = pd.read_excel(xlsx_path, sheet_name=xls.sheet_names[0])
        return compute_rmse_from_single_sheet(df)
    return compute_rmse_from_multi_sheet(xlsx_path)

def save_summary_plot(curves: pd.DataFrame, out_png: Path, title: str):
    if curves.empty:
        return
    plt.figure(figsize=(8, 4.5), dpi=200)
    for method, sub in curves.groupby("method"):
        plt.plot(sub["time"], sub["rmse"], label=method)
    plt.xlabel("Time")
    plt.ylabel("RMSE")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

def iter_excel_files(path: Path, recursive: bool):
    if path.is_file() and path.suffix.lower() in {".xlsx", ".xls"}:
        yield path
        return
    pattern = "**/*.xlsx" if recursive else "*.xlsx"
    yield from path.glob(pattern)

def main() -> None:
    parser = argparse.ArgumentParser(description="Compute RMSE summaries from Excel result files.")
    parser.add_argument("--input", required=True, help="Excel file or directory")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args()

    inp = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    all_summary = []
    all_curves = []

    for xlsx in iter_excel_files(inp, args.recursive):
        try:
            summary, curves = analyze_excel_file(xlsx)
        except Exception as exc:
            fail = pd.DataFrame([{"file": str(xlsx), "status": "failed", "error": str(exc)}])
            fail.to_csv(outdir / f"{xlsx.stem}_FAILED.csv", index=False)
            continue

        if not summary.empty:
            summary.insert(0, "file", str(xlsx))
            all_summary.append(summary)
            summary.to_csv(outdir / f"{xlsx.stem}_summary.csv", index=False)

        if not curves.empty:
            curves.insert(0, "file", str(xlsx))
            all_curves.append(curves)
            curves.to_csv(outdir / f"{xlsx.stem}_rmse_curve.csv", index=False)
            save_summary_plot(curves, outdir / f"{xlsx.stem}_rmse.png", title=xlsx.stem)

    if all_summary:
        pd.concat(all_summary, ignore_index=True).to_csv(outdir / "metrics_summary.csv", index=False)
    if all_curves:
        pd.concat(all_curves, ignore_index=True).to_csv(outdir / "metrics_curves.csv", index=False)

    print(f"Analysis outputs written to: {outdir}")

if __name__ == "__main__":
    main()
