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
            if isinstance(obj, (bool, int, float, str)):
                return json.JSONEncoder.default(self, obj)
            if isinstance(obj, np.bool_):
                return bool(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            try:
                if obj is pd.NA:
                    return str(obj)
            except AttributeError:
                pass

            if warn_on_unexpected_types:
                warnings.warn(
                    "Unexpected type '{}' for '{}'.\n"
                    "You can report this warning at https://github.com/mwouts/itables/issues\n"
                    "To silence this warning, please run:\n"
                    "    import itables.options as opt\n"
                    "    opt.warn_on_unexpected_types = False".format(type(obj), obj),
                    category=RuntimeWarning,
                )
            return str(obj)

    return TableValuesEncoder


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
