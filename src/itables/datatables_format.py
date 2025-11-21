import json
import re
import warnings

import numpy as np
import pandas as pd
import pandas.io.formats.format as fmt

try:
    import polars as pl
except ImportError:
    pl = None


JS_MAX_SAFE_INTEGER = 2**53 - 1
JS_MIN_SAFE_INTEGER = -(2**53 - 1)


def _format_column(x, pure_json=False):
    dtype_kind = x.dtype.kind
    if dtype_kind in ["b", "i", "s"]:
        return x

    try:
        x = fmt.format_array(x._values, None, justify="all", leading_space=False)
    except TypeError:
        # Older versions of Pandas don't have 'leading_space'
        x = fmt.format_array(x._values, None, justify="all")
    if dtype_kind == "f":
        try:
            x = np.array(x).astype(float)
        except ValueError:
            pass
        if pure_json:
            # While JavaScript accept these values,
            # JSON (in the streamlit component)
            # cannot encode non-finite float values
            x = [f if np.isfinite(f) else str(f) for f in x]

    return x


def generate_encoder(warn_on_unexpected_types=True):
    class TableValuesEncoder(json.JSONEncoder):

        def default(self, obj):
            """Convert numpy and pandas objects to JSON-serializable formats"""
            if isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                if np.isnan(obj) or np.isinf(obj):
                    return str(obj)
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif pd.api.types.is_categorical_dtype(obj):
                return obj.astype(str)
            elif pd.api.types.is_datetime64_dtype(obj):
                return str(obj)
            elif pl is not None and isinstance(obj, pl.Series):
                return obj.to_list()
            elif hasattr(obj, 'item'):  # For numpy scalar types
                return obj.item()
            elif isinstance(obj, (pd.Timestamp, pd.Period)):
                return str(obj)
            else:
                if warn_on_unexpected_types:
                    warnings.warn(
                        f"Object of type {type(obj)} is not JSON serializable. "
                        "Converting to string."
                    )
                return str(obj)

    return TableValuesEncoder


def _isetitem(df, i, value):
    """Older versions of Pandas don't have df.isetitem"""
    try:
        df.isetitem(i, value)
    except AttributeError:
        df.iloc[:, i] = value


def datatables_rows(df, count=None, warn_on_unexpected_types=False, pure_json=False):
    """Format the values in the table and return the data, row by row, as requested by DataTables"""
    # We iterate over columns using an index rather than the column name
    # to avoid an issue in case of duplicated column names #89
    if count is None or len(df.columns) == count:
        empty_columns = []
    else:
        # When the header requires more columns (#141), we append empty columns on the left
        missing_columns = count - len(df.columns)
        assert missing_columns > 0
        empty_columns = [len(df) * [None]] * missing_columns

    try:
        # Pandas DataFrame
        data = list(
            zip(
                *([_format_column(x, pure_json) for _, x in df.items()] + empty_columns)
            )
        )
        has_bigints = any(
            x.dtype.kind == "i"
            and ((x < JS_MIN_SAFE_INTEGER).any() or (x > JS_MAX_SAFE_INTEGER).any())
            for _, x in df.items()
        )
        js = json.dumps(
            data,
            cls=generate_encoder(warn_on_unexpected_types),
            allow_nan=not pure_json,
        )
    except AttributeError:
        # Polars DataFrame
        data = df.rows()
        import polars as pl

        has_bigints = any(
            (
                x.dtype == pl.Int64
                and ((x > JS_MAX_SAFE_INTEGER).any() or (x < JS_MIN_SAFE_INTEGER).any())
            )
            or ((x > JS_MAX_SAFE_INTEGER).any() and x.dtype == pl.UInt64)
            for x in (df[col] for col in df.columns)
        )
        js = json.dumps(data, cls=generate_encoder(False), allow_nan=not pure_json)

    if has_bigints:
        js = n_suffix_for_bigints(js, pure_json=pure_json)

    return js


def n_suffix_for_bigints(js, pure_json=False):
    """Convert numbers outside JavaScript's safe integer range to strings with 'n' suffix"""
    def replace_bigint(match):
        num_str = match.group(0)
        if '.' in num_str or 'e' in num_str.lower():
            return num_str  # Don't modify floats or scientific notation
        return f'"{num_str}n"'
    
    # Pattern to match integers outside JS safe range
    bigint_pattern = r'(?<!")(-?\d{16,})(?!")'
    return re.sub(bigint_pattern, replace_bigint, js)
