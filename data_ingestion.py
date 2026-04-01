"""
Data Ingestion Layer — reads virtually any file format into a clean DataFrame.
Supported: CSV, TSV, Excel (.xlsx/.xls), JSON, Parquet, XML, TXT, PDF
"""

import io
import json
import pandas as pd
import numpy as np
import streamlit as st

# ─── helpers ──────────────────────────────────────────────────────────────────

def _try_parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Attempt to convert columns that look like dates."""
    for col in df.columns:
        if df[col].dtype == object:
            sample = df[col].dropna().head(50).astype(str)
            date_hits = 0
            for val in sample:
                try:
                    pd.to_datetime(val)
                    date_hits += 1
                except Exception:
                    pass
            if date_hits >= len(sample) * 0.70:
                try:
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                except Exception:
                    pass
    return df


def _coerce_numerics(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce columns that look numeric but are stored as strings."""
    for col in df.columns:
        if df[col].dtype == object:
            converted = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
            if converted.notna().sum() / max(len(df), 1) > 0.80:
                df[col] = converted
    return df


def _basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip() for c in df.columns]
    df = _try_parse_dates(df)
    df = _coerce_numerics(df)
    return df


# ─── format readers ───────────────────────────────────────────────────────────

def _read_csv(file) -> pd.DataFrame:
    raw = file.read()
    file.seek(0)
    # detect delimiter
    for sep in [",", ";", "\t", "|"]:
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, encoding="utf-8-sig", low_memory=False)
            if df.shape[1] > 1:
                return df
        except Exception:
            pass
    return pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", low_memory=False)


def _read_tsv(file) -> pd.DataFrame:
    return pd.read_csv(file, sep="\t", encoding="utf-8-sig", low_memory=False)


def _read_excel(file) -> pd.DataFrame:
    xl = pd.ExcelFile(file)
    sheets = xl.sheet_names
    if len(sheets) == 1:
        return xl.parse(sheets[0])
    # pick the largest sheet
    dfs = {s: xl.parse(s) for s in sheets}
    return max(dfs.values(), key=lambda d: d.size)


def _read_json(file) -> pd.DataFrame:
    raw = json.load(file)
    if isinstance(raw, list):
        return pd.json_normalize(raw)
    elif isinstance(raw, dict):
        # try common nested patterns
        for key in raw:
            if isinstance(raw[key], list):
                return pd.json_normalize(raw[key])
        return pd.json_normalize([raw])
    return pd.DataFrame([raw])


def _read_parquet(file) -> pd.DataFrame:
    return pd.read_parquet(file)


def _read_xml(file) -> pd.DataFrame:
    try:
        return pd.read_xml(file)
    except Exception:
        import lxml.etree as ET
        tree = ET.parse(file)
        root = tree.getroot()
        rows = []
        for child in root:
            row = {}
            for elem in child:
                row[elem.tag] = elem.text
            if child.attrib:
                row.update(child.attrib)
            rows.append(row)
        return pd.DataFrame(rows)


def _read_txt(file) -> pd.DataFrame:
    content = file.read().decode("utf-8", errors="replace")
    lines = [l.strip() for l in content.splitlines() if l.strip()]
    # Check if it looks like a delimited file
    for sep in [",", "\t", "|", ";"]:
        if sep in lines[0]:
            rows = [l.split(sep) for l in lines]
            df = pd.DataFrame(rows[1:], columns=rows[0])
            return df
    # Fallback: each line is a "record"
    return pd.DataFrame({"text": lines})


def _read_pdf(file) -> pd.DataFrame:
    try:
        import pdfplumber
        dfs = []
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                for table in tables:
                    if table and len(table) > 1:
                        df = pd.DataFrame(table[1:], columns=table[0])
                        dfs.append(df)
                if not tables:
                    text = page.extract_text() or ""
                    lines = [l.strip() for l in text.splitlines() if l.strip()]
                    if lines:
                        dfs.append(pd.DataFrame({"text": lines}))
        if dfs:
            return pd.concat(dfs, ignore_index=True)
        return pd.DataFrame({"error": ["No extractable data found in PDF"]})
    except ImportError:
        return pd.DataFrame({"error": ["pdfplumber not installed"]})


# ─── public API ───────────────────────────────────────────────────────────────

READERS = {
    "csv":     _read_csv,
    "tsv":     _read_tsv,
    "xlsx":    _read_excel,
    "xls":     _read_excel,
    "json":    _read_json,
    "parquet": _read_parquet,
    "xml":     _read_xml,
    "txt":     _read_txt,
    "pdf":     _read_pdf,
}


def load_file(uploaded_file) -> pd.DataFrame:
    """
    Main entry point.  Accepts a Streamlit UploadedFile and returns a clean DataFrame.
    """
    ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    reader = READERS.get(ext)
    if reader is None:
        raise ValueError(f"Unsupported file type: .{ext}")
    df = reader(uploaded_file)
    df = _basic_clean(df)
    return df


def get_file_info(df: pd.DataFrame, filename: str) -> dict:
    """Return a rich metadata dict about a loaded DataFrame."""
    date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    num_cols  = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols  = df.select_dtypes(include="object").columns.tolist()

    info = {
        "filename":       filename,
        "rows":           len(df),
        "columns":        len(df.columns),
        "date_columns":   date_cols,
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "missing_values": int(df.isnull().sum().sum()),
        "memory_mb":      round(df.memory_usage(deep=True).sum() / 1e6, 2),
        "dtypes":         df.dtypes.astype(str).to_dict(),
        "date_range":     None,
    }

    if date_cols:
        col = date_cols[0]
        info["date_range"] = (str(df[col].min()), str(df[col].max()))

    return info
