"""人体装配动作识别工程。"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("assembly-motion")
except PackageNotFoundError:  # pragma: no cover - only an uninstalled source tree
    __version__ = "0+unknown"
