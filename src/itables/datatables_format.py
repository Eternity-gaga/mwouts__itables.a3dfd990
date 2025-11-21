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
    def n_suffix(matchobj):
        if pure_json:
            return matchobj.group(1) + '"' + matchobj.group(2) + '"' + matchobj.group(3)
        return (
            matchobj.group(1)
            + 'BigInt("'
            + matchobj.group(2)
            + '")'
            + matchobj.group(3)
        )

    big_int_re = re.compile(r"^([\[\s]+)(-?\d{16,})(\]*)$")
    parts = js.split(",")
    return ",".join(re.sub(big_int_re, n_suffix, part) for part in parts)
