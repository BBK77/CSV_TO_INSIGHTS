import os

import csv
import math
import argparse
from typing import Optional, Tuple, Dict, Any, List

import chardet
import pandas as pd
import numpy as np
import requests


def detect_encoding(file_path: str, sample_bytes: int = 600_000) -> str:
    with open(file_path, "rb") as f:
        raw = f.read(sample_bytes)
    result = chardet.detect(raw)
    enc = result.get("encoding") or "utf-8"
    return "utf-8" if enc.lower() in {"ascii", "utf8"} else enc


def detect_delimiter(file_path: str, encoding: str, sample_bytes: int = 300_000) -> str:
    with open(file_path, "rb") as f:
        raw = f.read(sample_bytes)
    try:
        text = raw.decode(encoding, errors="replace")
    except Exception:
        text = raw.decode("utf-8", errors="replace")

    try:
        dialect = csv.Sniffer().sniff(text, delimiters=[",", ";", "\t", "|", ":"])
        return dialect.delimiter
    except Exception:
        return ","


def try_parse_datetime(series: pd.Series) -> Optional[pd.Series]:
    if not pd.api.types.is_object_dtype(series) and not pd.api.types.is_string_dtype(series):
        return None
    sample = series.dropna()
    if sample.empty:
        return None
    parsed = pd.to_datetime(series, errors="coerce", infer_datetime_format=True, utc=False)
    success_ratio = parsed.notna().mean()
    return parsed if success_ratio >= 0.8 else None


def infer_logical_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        non_null = series.dropna().astype(str).str.strip().str.lower()
        unique_vals = set(non_null.unique()[:50])
        truthy = {"true", "t", "yes", "y", "1"}
        falsy = {"false", "f", "no", "n", "0"}
        if unique_vals and unique_vals.issubset(truthy.union(falsy)):
            return "boolean-like"
        return "string"
    return "unknown"


def try_float(x: Any) -> Optional[float]:
    try:
        if pd.isna(x):
            return None
        return float(x)
    except Exception:
        return None


def summarize_column(col: pd.Series, logical_type: str, max_top_values: int = 3) -> Dict[str, Any]:
    null_pct = float(col.isna().mean() * 100.0)
    unique_count = int(col.nunique(dropna=True))

    top_vals_list: List[Dict[str, Any]] = []
    vc = col.value_counts(dropna=True)
    for idx, (val, cnt) in enumerate(vc.items()):
        if idx >= max_top_values:
            break
        display_val = val
        if isinstance(val, float) and math.isnan(val):
            display_val = "NaN"
        top_vals_list.append({"value": str(display_val), "count": int(cnt)})

    stats: Dict[str, Any] = {}
    if logical_type in {"integer", "float"}:
        nonnull = pd.to_numeric(col, errors="coerce")
        stats = {
            "min": try_float(nonnull.min()),
            "max": try_float(nonnull.max()),
            "mean": try_float(nonnull.mean()),
            "median": try_float(nonnull.median()),
            "std": try_float(nonnull.std(ddof=1)),
        }
    elif logical_type == "datetime":
        nonnull = pd.to_datetime(col, errors="coerce")
        if nonnull.notna().any():
            stats = {
                "min": nonnull.min().strftime("%Y-%m-%d %H:%M:%S"),
                "max": nonnull.max().strftime("%Y-%m-%d %H:%M:%S"),
            }

    return {
        "null_pct": round(null_pct, 2),
        "unique": unique_count,
        "top_values": top_vals_list,
        "stats": stats,
        "logical_type": logical_type,
    }


def load_dataframe(
    file_path: str,
    encoding: Optional[str],
    delimiter: Optional[str],
    sample_rows: Optional[int],
) -> Tuple[pd.DataFrame, str, str]:
    enc = encoding or detect_encoding(file_path)
    delim = delimiter or detect_delimiter(file_path, enc)
    df = pd.read_csv(
        file_path,
        encoding=enc,
        sep=delim,
        engine="python",
        nrows=sample_rows if sample_rows and sample_rows > 0 else None,
        low_memory=False,
    )
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            parsed = try_parse_datetime(df[col])
            if parsed is not None:
                df[col] = parsed
    return df, enc, delim


def analyze_dataframe(
    df: pd.DataFrame,
    max_columns_in_summary: int = 12,
    max_top_values: int = 3,
) -> Dict[str, Any]:
    total_rows = int(len(df))
    total_columns = int(df.shape[1])

    col_summaries: Dict[str, Dict[str, Any]] = {}
    for col in df.columns:
        logical_type = infer_logical_type(df[col])
        col_summaries[col] = summarize_column(df[col], logical_type, max_top_values=max_top_values)

    high_null_cols = [c for c, s in col_summaries.items() if s["null_pct"] >= 50]
    id_like_cols = [c for c, s in col_summaries.items() if s["unique"] >= max(10, int(0.9 * total_rows))]
    date_cols = [c for c, s in col_summaries.items() if s["logical_type"] == "datetime"]

    return {
        "rows": total_rows,
        "columns": total_columns,
        "column_summaries": col_summaries,
        "high_null_columns": high_null_cols,
        "id_like_columns": id_like_cols,
        "date_columns": date_cols,
    }


def format_summary_text(
    file_path: str,
    enc: str,
    delim: str,
    analysis: Dict[str, Any],
    max_columns_in_summary: int = 12,
) -> str:
    lines: List[str] = []
    base = os.path.basename(file_path)
    lines.append(f"CSV Insights for: {base}")
    lines.append(f"Encoding: {enc} | Delimiter: '{delim}'")
    lines.append(f"Shape: {analysis['rows']:,} rows x {analysis['columns']} columns")

    if analysis["high_null_columns"]:
        lines.append(f"High-null columns (>=50%): {', '.join(analysis['high_null_columns'][:8])}")
    if analysis["id_like_columns"]:
        lines.append(f"High-cardinality columns: {', '.join(analysis['id_like_columns'][:8])}")
    if analysis["date_columns"]:
        lines.append(f"Date columns: {', '.join(analysis['date_columns'][:8])}")

    lines.append("")
    lines.append("Columns:")
    shown = 0
    for col, summary in analysis["column_summaries"].items():
        if shown >= max_columns_in_summary:
            lines.append("... (truncated)")
            break
        shown += 1
        null_pct = summary["null_pct"]
        ltype = summary["logical_type"]
        unique = summary["unique"]
        top_vals = ", ".join([f"{tv['value']} ({tv['count']})" for tv in summary["top_values"]])
        stats = summary["stats"]

        head = f"- {col}: {ltype}, null {null_pct:.2f}%, unique {unique}"
        lines.append(head)

        if top_vals:
            lines.append(f"  top: {top_vals}")

        if stats:
            stats_items = ", ".join([f"{k}={v}" for k, v in stats.items() if v is not None])
            if stats_items:
                lines.append(f"  stats: {stats_items}")

    return "\n".join(lines)


def post_to_slack(text: str, webhook_url: str) -> Tuple[bool, str]:
    try:
        resp = requests.post(webhook_url, json={"text": text}, timeout=15)
        if 200 <= resp.status_code < 300:
            return True, "Posted to Slack"
        return False, f"Slack error {resp.status_code}: {resp.text[:200]}"
    except Exception as e:
        return False, f"Slack exception: {e}"


def post_to_teams(text: str, webhook_url: str) -> Tuple[bool, str]:
    try:
        resp = requests.post(webhook_url, json={"text": text}, timeout=15)
        if 200 <= resp.status_code < 300:
            return True, "Posted to Teams"
        return False, f"Teams error {resp.status_code}: {resp.text[:200]}"
    except Exception as e:
        return False, f"Teams exception: {e}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CSV to Insights Bot: detect schema, summarize, and post to Slack/Teams."
    )
    parser.add_argument("--csv", required=True, help="Path to CSV file")
    parser.add_argument("--encoding", default=None, help="Override detected encoding")
    parser.add_argument("--delimiter", default=None, help="Override detected delimiter")
    parser.add_argument("--sample-rows", type=int, default=None, help="Read only first N rows for quick checks")
    parser.add_argument("--max-columns", type=int, default=12, help="Max columns to include in summary text")
    parser.add_argument("--max-top-values", type=int, default=3, help="Top values per column")
    parser.add_argument("--slack-webhook", default=os.getenv("SLACK_WEBHOOK_URL"), help="Slack incoming webhook URL")
    parser.add_argument("--teams-webhook", default=os.getenv("TEAMS_WEBHOOK_URL"), help="Teams incoming webhook URL")
    args = parser.parse_args()

    df, enc, delim = load_dataframe(
        file_path=args.csv,
        encoding=args.encoding,
        delimiter=args.delimiter,
        sample_rows=args.sample_rows,
    )
    analysis = analyze_dataframe(
        df,
        max_columns_in_summary=args.max_columns,
        max_top_values=args.max_top_values,
    )
    text = format_summary_text(
        file_path=args.csv,
        enc=enc,
        delim=delim,
        analysis=analysis,
        max_columns_in_summary=args.max_columns,
    )

    print(text)

    results = []
    if args.slack_webhook:
        ok, msg = post_to_slack(text, args.slack_webhook)
        results.append(("Slack", ok, msg))
    if args.teams_webhook:
        ok, msg = post_to_teams(text, args.teams_webhook)
        results.append(("Teams", ok, msg))

    for svc, ok, msg in results:
        print(f"{svc}: {'OK' if ok else 'FAILED'} - {msg}")


if __name__ == "__main__":
    main()
