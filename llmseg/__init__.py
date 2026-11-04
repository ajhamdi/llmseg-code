"""LLMSeg: training-free text-prompted image segmentation with a multimodal LLM and B-splines.

    import llmseg
    result = llmseg.segment("photo.jpg", "the cat")
    result.mask            # (H, W) bool
    result.save_svg("cat.svg")
"""

__version__ = "1.1.0"

from .api import Instance, Result, segment  # noqa: E402

__all__ = ["segment", "Result", "Instance", "__version__"]
