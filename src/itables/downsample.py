import math

import pandas as pd

from .datatables_format import _isetitem


def nbytes(df):
    try:
        return sum(x.values.nbytes for _, x in df.items())
    except AttributeError:
        # Polars DataFrame
        return df.estimated_size()


def as_nbytes(mem):
    """Convert a memory specification to bytes.
    
    Args:
        mem: Either a number (interpreted as bytes) or a string with a unit suffix
             (e.g., '1KB', '500MB', '2GB').
             
    Returns:
        int: The number of bytes.
    """
    if isinstance(mem, (int, float)):
        return int(mem)
    
    if isinstance(mem, str):
        mem = mem.strip().upper()
        if mem.endswith('KB'):
            return int(float(mem[:-2]) * 1024)
        elif mem.endswith('MB'):
            return int(float(mem[:-2]) * 1024 ** 2)
        elif mem.endswith('GB'):
            return int(float(mem[:-2]) * 1024 ** 3)
        elif mem.endswith('TB'):
            return int(float(mem[:-2]) * 1024 ** 4)
        elif mem.endswith('B'):
            return int(float(mem[:-1]))
        else:
            # No suffix, assume bytes
            return int(float(mem))
    
    raise ValueError(f"Invalid memory specification: {mem}")


def downsample(df, max_rows=0, max_columns=0, max_bytes=0):
    """Return a subset of the dataframe that fits the limits"""
    org_rows, org_columns, org_bytes = len(df), len(df.columns), nbytes(df)
    max_bytes_numeric = as_nbytes(max_bytes)
    df = _downsample(
        df, max_rows=max_rows, max_columns=max_columns, max_bytes=max_bytes_numeric
    )

    if len(df) < org_rows or len(df.columns) < org_columns:
        link = '<a href="https://mwouts.github.io/itables/downsampling.html">downsampled</a>'
        reasons = []
        if org_rows > max_rows > 0:
            reasons.append("maxRows={}".format(max_rows))
        if org_columns > max_columns > 0:
            reasons.append("maxColumns={}".format(max_columns))
        if org_bytes > max_bytes_numeric > 0:
            reasons.append("maxBytes={}".format(max_bytes))

        warning = "{} from {:,d}x{:,d} to {:,d}x{:,d} as {}".format(
            link,
            org_rows,
            org_columns,
            len(df),
            len(df.columns),
            " and ".join(reasons),
        )

        return df, warning

    return df, ""


def shrink_towards_target_aspect_ratio(
    rows, columns, shrink_factor, target_aspect_ratio
):
    # current and target aspect ratio
    aspect_ratio = rows / float(columns)

    # Optimization problem:
    # row_shrink_factor * column_shrink_factor = shrink_factor
    # row_shrink_factor / column_shrink_factor * aspect_ratio = target_aspect_ratio (equal or closer to)
    # with 0 < row_shrink_factor, column_shrink_factor <= 1

    # row and column natural shrink factors
    row_shrink_factor = min(1, max(target_aspect_ratio / aspect_ratio, shrink_factor))
    column_shrink_factor = min(
        1, max(aspect_ratio / target_aspect_ratio, shrink_factor)
    )

    # and in case the above is not enough, we shrink in both directions
    common_shrink_factor = math.sqrt(
        shrink_factor / (row_shrink_factor * column_shrink_factor)
    )

    row_shrink_factor *= common_shrink_factor
    column_shrink_factor *= common_shrink_factor

    return int(rows * row_shrink_factor), int(columns * column_shrink_factor)


def _downsample(df, max_rows=0, max_columns=0, max_bytes=0,
    target_aspect_ratio=None):
    """Implementation of downsample - may be called recursively"""
    if max_rows <= 0 and max_columns <= 0 and max_bytes <= 0:
        return df

    rows = len(df)
    columns = len(df.columns)
    bytes_size = nbytes(df)

    # Check if already within limits
    if (max_rows <= 0 or rows <= max_rows) and \
       (max_columns <= 0 or columns <= max_columns) and \
       (max_bytes <= 0 or bytes_size <= max_bytes):
        return df

    # Calculate required shrink factor
    shrink_factor = 1.0
    if max_rows > 0 and rows > max_rows:
        shrink_factor = min(shrink_factor, max_rows / float(rows))
    if max_columns > 0 and columns > max_columns:
        shrink_factor = min(shrink_factor, max_columns / float(columns))
    if max_bytes > 0 and bytes_size > max_bytes:
        shrink_factor = min(shrink_factor, max_bytes / float(bytes_size))

    # Calculate new dimensions
    if target_aspect_ratio is not None:
        new_rows, new_columns = shrink_towards_target_aspect_ratio(
            rows, columns, shrink_factor, target_aspect_ratio
        )
    else:
        new_rows = int(rows * shrink_factor) if max_rows > 0 else rows
        new_columns = int(columns * shrink_factor) if max_columns > 0 else columns

    # Ensure we don't go below 1 in either dimension
    new_rows = max(1, new_rows)
    new_columns = max(1, new_columns)

    # Apply downsampling
    if new_rows < rows:
        step = max(1, int(rows / new_rows))
        df = df.iloc[::step, :]
    if new_columns < columns:
        step = max(1, int(columns / new_columns))
        df = df.iloc[:, ::step]

    # Recursively check if further downsampling is needed (mainly for byte size)
    return _downsample(
        df,
        max_rows=max_rows,
        max_columns=max_columns,
        max_bytes=max_bytes,
        target_aspect_ratio=target_aspect_ratio
    )
