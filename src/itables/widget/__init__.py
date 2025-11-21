import importlib.metadata
import pathlib

import anywidget
import traitlets

from itables.javascript import get_itables_extension_arguments

try:
    __version__ = importlib.metadata.version("itables_anywidget")
except importlib.metadata.PackageNotFoundError:
    __version__ = "unknown"


class ITable(anywidget.AnyWidget):
    _esm = pathlib.Path(__file__).parent / 'static' / 'widget.js'
    _css = pathlib.Path(__file__).parent / 'static' / 'widget.css'
    caption = traitlets.Unicode().tag(sync=True)
    classes = traitlets.Unicode().tag(sync=True)
    style = traitlets.Unicode().tag(sync=True)
    selected_rows = traitlets.List(traitlets.Int).tag(sync=True)
    _data = traitlets.List(traitlets.List()).tag(sync=True)
    _columns = traitlets.List(traitlets.Dict()).tag(sync=True)
    _filtered_row_count = traitlets.Int().tag(sync=True)
    _downsampling_warning = traitlets.Unicode().tag(sync=True)
    _dt_args = traitlets.Dict().tag(sync=True)
    _destroy_and_recreate = traitlets.Int(0).tag(sync=True)

    def __init__(self, df=None, caption=None, selected_rows=None, **kwargs) -> None:
        """Initialize the widget with optional DataFrame, caption, and selected rows"""
        super().__init__()
        
        if df is not None:
            self.df = df
            
        if caption is not None:
            self.caption = caption
            
        if selected_rows is not None:
            self.selected_rows = selected_rows
            
        self._dt_args = get_itables_extension_arguments(**kwargs)

    def update(self, df=None, caption=None, selected_rows=None, **kwargs):
        """
        Update either the table data, attributes, or the arguments passed
        to DataTable. Arguments that are not mentioned
        """
        if df is not None:
            self.df = df
            
        if caption is not None:
            self.caption = caption
            
        if selected_rows is not None:
            self.selected_rows = selected_rows
            
        if kwargs:
            self._update_dt_args(kwargs)

    def _update_dt_args(self, dt_args):
        """Update the DataTable arguments"""
        current_args = self._dt_args.copy()
        current_args.update(dt_args)
        self._dt_args = current_args
        self._destroy_and_recreate += 1  # Force widget recreation

    @property
    def df(self):
        """Get the DataFrame data"""
        return self._data

    @df.setter
    def df(self, df):
        """Set the DataFrame data"""
        if hasattr(df, 'to_dict'):  # Handle pandas DataFrame
            self._data = [list(row.values()) for row in df.to_dict('records')]
            self._columns = [{'title': col, 'data': col} for col in df.columns]
        else:  # Assume it's already in the right format
            self._data = df
