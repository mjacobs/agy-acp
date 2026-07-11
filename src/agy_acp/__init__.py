"""agy-acp: ACP stdio bridge for the Google Antigravity SDK."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("agy-acp")
except PackageNotFoundError:  # pragma: no cover - source tree without install
    __version__ = "0.0.0+unknown"
