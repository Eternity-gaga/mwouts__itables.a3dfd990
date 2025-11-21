import streamlit.components.v1 as components

from .javascript import get_itables_extension_arguments
from .utils import find_package_file

_streamlit_component_func = components.declare_component(
    "itables_for_streamlit", path=find_package_file("itables_for_streamlit")
)


def interactive_table(df, caption=None, **kwargs):
    """Display an interactive table in a Streamlit app using the iTables library.
    
    Args:
        df: A pandas DataFrame to display as an interactive table
        caption: Optional caption for the table
        **kwargs: Additional arguments passed to the iTables component
    """
    itables_args = get_itables_extension_arguments(df, caption=caption, **kwargs)
    return _streamlit_component_func(**itables_args)
