"""Python API: one call from (image, text) to masks.

    import llmseg

    result = llmseg.segment("data/toy/cat.jpg", "the cat")
    result.mask                      # (H, W) bool, union of every instance
    for inst in result.instances:    # per instance: id, label, confidence, box, mask
        print(inst.label, inst.box, inst.mask.sum())
    result.save_svg("cat.svg")       # vector outline
    result.overlay().show()          # PIL image of the final overlay

Any keyword of the command line works here too (``model``, ``provider``,
``base_url``, ``iterations``, ``max_instances``, ``topology``, ``refine_box``,
``postprocess``, ``timeout``). Every intermediate record lands in ``out_dir``
(a fresh temporary directory by default), exactly as with the ``llmseg`` command.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import export as X
from . import llm
from . import pipeline


@dataclass
class Instance:
    id: int
    label: str
    confidence: float | None
    box: list            # [x1, y1, x2, y2], pixels
    mask: np.ndarray     # (H, W) bool


@dataclass
class Result:
    query: str
    model: str
    image: Path
    width: int
    height: int
    instances: list
    out_dir: Path
    usage: dict = field(default_factory=dict)
    record: dict = field(default_factory=dict)

    @property
    def mask(self) -> np.ndarray:
        """Union of every instance mask, (H, W) bool."""
        m = np.zeros((self.height, self.width), dtype=bool)
        for inst in self.instances:
            m |= inst.mask
        return m

    def _dicts(self) -> list:
        return [vars(inst) for inst in self.instances]

    def polygons(self, tolerance: float = 1.0) -> dict:
        return X.to_polygons(self._dicts(), self.width, self.height, tolerance)

    def to_svg(self, image_href: str | None = None, tolerance: float = 1.0) -> str:
        return X.to_svg(self._dicts(), self.width, self.height, image_href, tolerance)

    def save_svg(self, path, image_href: str | None = None, tolerance: float = 1.0) -> Path:
        path = Path(path)
        path.write_text(self.to_svg(image_href, tolerance))
        return path

    def to_coco(self, image_id: int = 0, tolerance: float = 1.0) -> dict:
        return X.to_coco(self._dicts(), self.width, self.height, image_id, self.image.name, tolerance)

    def save_mask(self, path) -> Path:
        path = Path(path)
        Image.fromarray((self.mask * 255).astype(np.uint8)).save(path)
        return path

    def overlay(self) -> Image.Image:
        """The final overlay (stage-2 overlay when refinement was skipped)."""
        for name in ("recseg.png", "seg.png"):
            if (self.out_dir / name).exists():
                return Image.open(self.out_dir / name).convert("RGB")
        return Image.open(self.image).convert("RGB")

    def steps(self) -> list:
        """Overlay paths in refinement order: stage 2, then each pass, then the final overlay."""
        frames = [self.out_dir / "seg.png"]
        for p in self.record.get("passes", []):
            k = p["index"]
            post, raw = self.out_dir / f"recseg_iter{k}_post.png", self.out_dir / f"recseg_iter{k}.png"
            frames.append(post if post.exists() else raw)
        return [f for f in frames if f.exists()]

    def __repr__(self) -> str:
        return (f"Result(query={self.query!r}, model={self.model!r}, instances={len(self.instances)}, "
                f"coverage={100 * self.mask.mean():.1f}%, out_dir='{self.out_dir}')")


def _as_image_path(image, out_dir: Path) -> Path:
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if isinstance(image, Image.Image):
        path = out_dir / "input.png"
        image.convert("RGB").save(path)
        return path
    raise TypeError(f"image must be a path, PIL.Image or numpy array, not {type(image).__name__}")


def segment(image, query: str, model: str | None = None, *, provider: str = "auto",
            base_url: str | None = None, api_key: str | None = None,
            iterations: int = pipeline.DEFAULT_ITERATIONS, max_instances: int = pipeline.MAX_INSTANCES,
            topology: bool = False, refine_box: bool = False, postprocess: bool = True,
            timeout: float | None = None, out_dir=None) -> Result:
    """Segment every instance of ``query`` in ``image``; raises ``RuntimeError`` on failure.

    ``image`` is a path, a PIL image or an (H, W, 3) uint8 array. ``api_key`` is used
    for this call's provider instead of the environment. ``base_url`` (or
    ``provider="local"``) targets a local OpenAI-compatible server.
    """
    out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="llmseg_"))
    out.mkdir(parents=True, exist_ok=True)
    path = _as_image_path(image, out)
    if base_url and provider == "auto":
        provider = "local"
    llm.configure(provider=provider, timeout=timeout or llm.DEFAULT_TIMEOUT, base_url=base_url or "",
                  api_keys={})
    if api_key:
        target = provider if provider != "auto" else (llm.infer_provider(model) if model else None)
        if target is None:
            raise ValueError("api_key needs a model or a provider to know which API it belongs to")
        llm.configure(api_keys={target: api_key})
    model, provider = llm.resolve_model(model, provider)
    llm.configure(provider=provider)

    code = pipeline.run(path, query, model, out, iterations, max_instances, topology=topology,
                        refine_box=refine_box, postprocess=postprocess)
    if code != 0:
        raise RuntimeError(pipeline.last_error or f"llmseg failed (see {out})")
    insts, W, H = X.load_instances(out)
    record = {}
    for name in ("recseg.json", "seg.json"):
        if (out / name).exists():
            record = json.loads((out / name).read_text())
            break
    return Result(query=query, model=model, image=path, width=W, height=H, out_dir=out,
                  instances=[Instance(id=i["id"], label=i.get("label") or "object",
                                      confidence=i.get("confidence"), box=i.get("box"), mask=i["mask"])
                             for i in insts],
                  usage=record.get("usage", {}), record=record)
