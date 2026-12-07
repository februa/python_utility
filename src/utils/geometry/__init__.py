"""geometry 名前空間の公開 API。"""

from .array_geometry import ArrayGeometry
from . import arrays

__all__ = [
    "ArrayGeometry",
    "arrays",
]
