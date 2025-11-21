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
    _esm = pathlib.Path(__file__).parent / "static" / "widget.js"
    _css = pathlib.Path(__file__).parent / "static" / "widget.css"

    # public traits
    caption = traitlets.Unicode().tag(sync=True)
    classes = traitlets.Unicode().tag(sync=True)
    style = traitlets.Unicode().tag(sync=True)
    selected_rows = traitlets.List(traitlets.Int).tag(sync=True)

    # private traits that relate to df or to the DataTable arguments
    # (use .update() to update them)
    _data = traitlets.List(traitlets.List()).tag(sync=True)
    _columns = traitlets.List(traitlets.Dict()).tag(sync=True)
    _filtered_row_count = traitlets.Int().tag(sync=True)
    _downsampling_warning = traitlets.Unicode().tag(sync=True)
    _dt_args = traitlets.Dict().tag(sync=True)
    _destroy_and_recreate = traitlets.Int(0).tag(sync=True)

    def __init__(self, df=None, caption=None, selected_rows=None, **kwargs) -> None:
        super().__init__()

        dt_args, other_args = get_itables_extension_arguments(
            df, caption, selected_rows, **kwargs
        )
        self._df = df
        self.caption = other_args.pop("caption") or ""
        self.classes = other_args.pop("classes")
        self.style = other_args.pop("style")
        self.selected_rows = other_args.pop("selected_rows")

        self._data = dt_args.pop("data")
        self._columns = dt_args.pop("columns")
        self._dt_args = dt_args
        self._downsampling_warning = other_args.pop("downsampling_warning") or ""
        self._filtered_row_count = other_args.pop("filtered_row_count", 0)
        assert not other_args, other_args

    def _update_dt_args(self, dt_args):
        changed = False
        for key, value in dt_args.items():
            pass

        return changed

    @property
    def df(self):
        return self._df

    @df.setter
    def df(self, df):
        """TODO: Implement this function"""
        self._df = df
        dt_args, other_args = get_itables_extension_arguments(
            df, self.caption, self.selected_rows,
            classes=self.classes,
            style=self.style
        )
        self._data = dt_args.pop("data")
        self._columns = dt_args.pop("columns")
        self._update_dt_args(dt_args)
        self._downsampling_warning = other_args.pop("downsampling_warning") or ""
        self._filtered_row_count = other_args.pop("filtered_row_count", 0)
        self._destroy_and_recreate += 1
