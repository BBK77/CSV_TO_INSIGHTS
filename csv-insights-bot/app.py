from flask import Flask, render_template, request, jsonify
import pandas as pd
import chardet
import csv
import io
import math
from typing import Dict, Any, List

app = Flask(__name__)


def detect_encoding_bytes(raw: bytes) -> str:
    result = chardet.detect(raw)
    enc = result.get("encoding") or "utf-8"
    return "utf-8" if enc.lower() in {"ascii", "utf8"} else enc


def detect_delimiter_text(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text, delimiters=[",", ";", "\t", "|", ":"])
        return dialect.delimiter
    except Exception:
        return ","


def try_parse_datetime(series: pd.Series):
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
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


def try_float(x):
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


def analyze_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    total_rows = int(len(df))
    total_columns = int(df.shape[1])

    col_summaries: Dict[str, Dict[str, Any]] = {}
    for col in df.columns:
        logical_type = infer_logical_type(df[col])
        col_summaries[col] = summarize_column(df[col], logical_type, max_top_values=3)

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


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/insights")
def api_insights():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    raw = f.read()
    if not raw:
        return jsonify({"error": "Empty file"}), 400

    enc = detect_encoding_bytes(raw)
    try:
        text = raw.decode(enc, errors="replace")
    except Exception:
        text = raw.decode("utf-8", errors="replace")
    delim = detect_delimiter_text(text)

    df = pd.read_csv(io.BytesIO(raw), encoding=enc, sep=delim, engine="python", low_memory=False)

    # Attempt datetime coercion
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            parsed = try_parse_datetime(df[col])
            if parsed is not None:
                df[col] = parsed

    analysis = analyze_dataframe(df)
    return jsonify({
        "encoding": enc,
        "delimiter": delim,
        "filename": f.filename,
        "analysis": analysis,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
