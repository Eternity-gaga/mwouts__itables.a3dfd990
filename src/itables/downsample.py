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


def shrink_towards_target_aspect_ratio(rows, columns, shrink_factor,
    target_aspect_ratio):
    """Calculate new dimensions that reduce the size by shrink_factor while
    moving towards the target aspect ratio.
    
    Args:
        rows: Current number of rows
        columns: Current number of columns
        shrink_factor: Factor by which to reduce the total size (0 < shrink_factor < 1)
        target_aspect_ratio: Desired rows/columns ratio
        
    Returns:
        Tuple of (new_rows, new_columns) as integers
    """
    current_area = rows * columns
    target_area = current_area * shrink_factor
    
    # To achieve target aspect ratio, we solve:
    # new_rows / new_columns = target_aspect_ratio
    # new_rows * new_columns = target_area
    new_columns = math.sqrt(target_area / target_aspect_ratio)
    new_rows = target_aspect_ratio * new_columns
    
    # Ensure we don't exceed original dimensions and return integers
    new_rows = min(rows, int(new_rows))
    new_columns = min(columns, int(new_columns))
    
    # Ensure at least 1 row and column
    new_rows = max(1, new_rows)
    new_columns = max(1, new_columns)
    
    return new_rows, new_columns


def _downsample(df, max_rows=0, max_columns=0, max_bytes=0, target_aspect_ratio=None):
    """Implementation of downsample - may be called recursively"""
    if len(df) > max_rows > 0:
        second_half = max_rows // 2
        first_half = max_rows - second_half
        if second_half:
            try:
                df = pd.concat((df.iloc[:first_half], df.iloc[-second_half:]))
            except AttributeError:
                df = df.head(first_half).vstack(df.tail(second_half))
        else:
            try:
                df = df.iloc[:first_half]
            except AttributeError:
                df = df.head(first_half)

    if len(df.columns) > max_columns > 0:
        second_half = max_columns // 2
        first_half = max_columns - second_half
        if second_half:
            try:
                df = pd.concat(
                    (df.iloc[:, :first_half], df.iloc[:, -second_half:]), axis=1
                )
            except AttributeError:
                df = df[df.columns[:first_half]].hstack(df[df.columns[-second_half:]])
        else:
            try:
                df = df.iloc[:, :first_half]
            except AttributeError:
                df = df[df.columns[:first_half]]

    df_nbytes = nbytes(df)
    if df_nbytes > max_bytes > 0:
        if target_aspect_ratio is None:
            if max_rows > 0 and max_columns > 0:
                target_aspect_ratio = max_rows / float(max_columns)
            else:
                target_aspect_ratio = 1.0

        max_rows, max_columns = shrink_towards_target_aspect_ratio(
            len(df),
            len(df.columns),
            shrink_factor=max_bytes / float(df_nbytes),
            target_aspect_ratio=target_aspect_ratio,
        )

        if max_rows > 0 and max_columns > 0:
            return _downsample(
                df, max_rows, max_columns, max_bytes, target_aspect_ratio
            )

        # max_bytes is smaller than the average size of one cell
        try:
            df = df.iloc[:1, :1]
            _isetitem(df, 0, ["..."])
        except AttributeError:
            import polars as pl  # noqa

            df = pl.DataFrame({df.columns[0]: ["..."]})
        return df

    return df
