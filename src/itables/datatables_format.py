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
    """Format a pandas Series into a list of values suitable for JSON serialization"""
    if hasattr(x, 'array'):  # pandas Series
        x = x.array
    if hasattr(x, 'tolist'):  # numpy array
        x = x.tolist()
    if not isinstance(x, (list, tuple)):
        x = [x]
    
    formatted = []
    for val in x:
        if pd.isna(val):
            formatted.append(None if pure_json else str(val))
        elif isinstance(val, (np.bool_, np.integer, np.floating)):
            formatted.append(val.item())
        else:
            formatted.append(val)
    return formatted


def generate_encoder(warn_on_unexpected_types=True):
    """Returns a JSON encoder that handles numpy and pandas types"""
    class CustomEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer, np.int64)):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, pd.Timestamp):
                return obj.isoformat()
            elif pl is not None and isinstance(obj, pl.datetime):
                return obj.isoformat()
            elif warn_on_unexpected_types:
                warnings.warn(
                    f"Object of type {type(obj)} is not JSON serializable. "
                    "Converting to string as fallback."
                )
                return str(obj)
            return super().default(obj)

    return CustomEncoder


def _isetitem(df, i, value):
    """Older versions of Pandas don't have df.isetitem"""
    try:
        df.isetitem(i, value)
    except AttributeError:
        df.iloc[:, i] = value


def datatables_rows(df, count=None, warn_on_unexpected_types=False,
    pure_json=False):
    """Format the values in the table and return the data, row by row, as requested by DataTables"""
    """TODO: Implement this function"""
    if count is not None:
        df = df.head(count)

    # Format each column
    for i in range(len(df.columns)):
        col = df.iloc[:, i]
        formatted = _format_column(col, pure_json)
        _isetitem(df, i, formatted)

    # Convert to list of dicts
    data = df.to_dict(orient="records")

    # Convert to JSON with proper handling of special types
    encoder = generate_encoder(warn_on_unexpected_types)
    js = json.dumps(data, cls=encoder)

    # Handle big integers
    js = n_suffix_for_bigints(js, pure_json)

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
