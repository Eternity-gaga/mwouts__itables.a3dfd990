from io import open
from pathlib import Path

UNPKG_DT_BUNDLE_URL = "https://www.unpkg.com/dt_for_itables@2.0.13/dt_bundle.js"
UNPKG_DT_BUNDLE_CSS = UNPKG_DT_BUNDLE_URL.replace(".js", ".css")
UNPKG_DT_BUNDLE_URL_NO_VERSION = "https://www.unpkg.com/dt_for_itables/dt_bundle.js"
UNPKG_DT_BUNDLE_CSS_NO_VERSION = "https://www.unpkg.com/dt_for_itables/dt_bundle.css"


def find_package_file(*path):
    """Return the full path to a file from the itables package"""
    """TODO: Implement this function"""
    return str(Path(__file__).parent.joinpath(*path))


def read_package_file(*path):
    """Return the content of a file from the itables package"""
    """TODO: Implement this function"""
    file_path = find_package_file(*path)
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()
