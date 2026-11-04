"""Vector and interchange exports of a finished run.

The pipeline's masks are filled B-spline loops, so their boundaries are smooth
curves rather than pixel staircases. These exports trace each instance's final
mask back into compact vector form:

    svg        mask.svg       one <path> per instance (holes kept via even-odd fill);
                              scales to any size, opens in a browser / Figma / Inkscape
    polygons   polygons.json  per instance: label, confidence, box, polygon rings [[x, y], ...]
    coco       coco.json      COCO-style annotations (polygon + RLE segmentation, bbox,
                              area, score) for CVAT / Label Studio / FiftyOne imports

All coordinates are absolute pixels of the input image, origin top-left.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np

from . import geometry as G

FORMATS = ("svg", "polygons", "coco")
FILENAMES = {"svg": "mask.svg", "polygons": "polygons.json", "coco": "coco.json"}
PALETTE = ("#00c8ff", "#ff4f8b", "#ffd400", "#4fd65a", "#b26bff", "#ff8a1f", "#2ee6c9", "#ff5c5c")


def mask_to_polygons(mask: np.ndarray, tolerance: float = 1.0, min_points: int = 3) -> list:
    """Boundary rings of a binary mask, each [[x, y], ...] in pixel coordinates.

    Outer boundaries and hole boundaries are both returned; with an even-odd fill
    rule the rings reproduce the mask, holes included. ``tolerance`` (pixels) is the
    Douglas-Peucker simplification distance; 0 keeps every contour vertex.
    """
    from skimage import measure

    m = np.pad(np.asarray(mask, dtype=bool), 1)
    rings = []
    for contour in measure.find_contours(m.astype(np.float32), 0.5):
        if tolerance > 0:
            contour = measure.approximate_polygon(contour, tolerance=tolerance)
        if len(contour) < min_points + 1:   # find_contours closes rings by repeating the first point
            continue
        pts = contour[:-1] if np.allclose(contour[0], contour[-1]) else contour
        rings.append([[round(float(c) - 1.0 + 0.5, 2), round(float(r) - 1.0 + 0.5, 2)] for r, c in pts])
    return rings


def _path_d(rings: list) -> str:
    return " ".join("M " + " L ".join(f"{x:g} {y:g}" for x, y in ring) + " Z" for ring in rings)


def to_svg(instances: list, width: int, height: int, image_href: str | None = None,
           tolerance: float = 1.0, opacity: float = 0.45) -> str:
    """SVG document with one filled path per instance (``instances``: dicts with mask + label)."""
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
             f'viewBox="0 0 {width} {height}" width="{width}" height="{height}">']
    if image_href:
        parts.append(f'  <image href="{escape(image_href)}" x="0" y="0" width="{width}" height="{height}"/>')
    for k, inst in enumerate(instances):
        rings = mask_to_polygons(inst["mask"], tolerance)
        if not rings:
            continue
        color = PALETTE[k % len(PALETTE)]
        label = escape(str(inst.get("label") or "object"))
        parts.append(f'  <path id="instance-{inst.get("id", k)}" data-label="{label}" d="{_path_d(rings)}" '
                     f'fill="{color}" fill-opacity="{opacity}" fill-rule="evenodd" '
                     f'stroke="{color}" stroke-width="2" stroke-linejoin="round"><title>{label}</title></path>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def to_polygons(instances: list, width: int, height: int, tolerance: float = 1.0) -> dict:
    return {"width": width, "height": height, "instances": [
        {"id": inst.get("id", k), "label": inst.get("label"), "confidence": inst.get("confidence"),
         "box": inst.get("box"), "polygons": mask_to_polygons(inst["mask"], tolerance)}
        for k, inst in enumerate(instances)]}


def to_coco(instances: list, width: int, height: int, image_id: int = 0,
            file_name: str | None = None, tolerance: float = 1.0) -> dict:
    """A minimal COCO dataset dict: one image, one category per distinct label."""
    labels = []
    for inst in instances:
        lb = str(inst.get("label") or "object")
        if lb not in labels:
            labels.append(lb)
    anns = []
    for k, inst in enumerate(instances):
        mask = np.asarray(inst["mask"], dtype=bool)
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        x1, y1 = int(xs.min()), int(ys.min())
        rings = mask_to_polygons(mask, tolerance)
        anns.append({
            "id": len(anns) + 1, "image_id": image_id,
            "category_id": labels.index(str(inst.get("label") or "object")) + 1,
            "bbox": [x1, y1, int(xs.max()) - x1 + 1, int(ys.max()) - y1 + 1],
            "area": int(mask.sum()), "iscrowd": 0,
            "score": inst.get("confidence"),
            "segmentation": [[c for pt in ring for c in pt] for ring in rings],
            "rle": G.mask_to_rle(mask),
        })
    return {"images": [{"id": image_id, "width": width, "height": height,
                        **({"file_name": file_name} if file_name else {})}],
            "categories": [{"id": i + 1, "name": lb} for i, lb in enumerate(labels)],
            "annotations": anns}


def load_instances(out: Path) -> tuple:
    """(instances with decoded final masks, width, height) from a run's ``instances.json``."""
    rec = json.loads((Path(out) / "instances.json").read_text())
    insts = [{**inst, "mask": G.rle_to_mask(inst["rec_rle"])} for inst in rec.get("instances", [])]
    return insts, int(rec["width"]), int(rec["height"])


def export_dir(out: Path, formats, image_href: str | None = None, tolerance: float = 1.0) -> list:
    """Write the requested exports of a finished run directory; returns the written paths."""
    out = Path(out)
    insts, W, H = load_instances(out)
    query = ""
    if (out / "detect.json").exists():
        query = json.loads((out / "detect.json").read_text()).get("query", "")
    written = []
    for fmt in formats:
        path = out / FILENAMES[fmt]
        if fmt == "svg":
            path.write_text(to_svg(insts, W, H, image_href=image_href, tolerance=tolerance))
        elif fmt == "polygons":
            path.write_text(json.dumps({"query": query, **to_polygons(insts, W, H, tolerance)}, indent=2))
        elif fmt == "coco":
            path.write_text(json.dumps(to_coco(insts, W, H, tolerance=tolerance), indent=2))
        written.append(path)
    return written
