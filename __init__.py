"""T8star-Aix Vidu S3. V3 registration stays CPU-only and offline."""
from .vidus3 import __version__
from .nodes_v3 import comfy_entrypoint

WEB_DIRECTORY = "./web"
__all__ = ("comfy_entrypoint", "WEB_DIRECTORY", "__version__")
