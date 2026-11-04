#!/usr/bin/env python3
"""Minimal llmseg geometry: replay a segmentation state file into a mask + overlay.

The agent is the vision model. It writes `state.json`; this script only
rasterizes it. Deps: numpy, pillow.

    python seg.py STATE.json [-o overlay.png] [--mask-out mask.png] [--clean]

State (all coordinates are pixels of the WORK image, see below):
{
  "image": "path/to/image.jpg",
  "instances": [{"id": 0, "label": "cat", "box": [x1, y1, x2, y2],
                 "splines": [{"role": "outer"|"hole", "degree": 1|3,
                              "control_points": [[x, y], ...]}]}],
  "passes": [[{"type": "positive"|"negative", "instance_id": 0,
               "box": [x1, y1, x2, y2],
               "splines": [{"degree": 3, "control_points": [[x, y], ...]}]}]]
}

The WORK image is the input resized so its long side is <= 1000 px (never
upscaled). `-o` writes the overlay at work size (the image you look at and
whose pixels you read coordinates from); `--mask-out` writes the binary mask at
the ORIGINAL image size.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

WORK_LONG = 1000
LOCK_ALPHA = 0.5          # opposing edit erodes a pixel's commitment by this much
TINT = np.array([0, 200, 255], float)
TINT_ALPHA = 0.25


def work_image(path):
    img = Image.open(path).convert("RGB")
    s = min(1.0, WORK_LONG / max(img.size))
    if s < 1.0:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return img


def closed_bspline(ctrl, degree, n):
    """Sample a closed uniform B-spline (degree 3) or the closed polygon (degree 1)."""
    ctrl = np.asarray(ctrl, float)
    if degree != 3 or len(ctrl) < 4:
        return ctrl
    t = np.linspace(0, 1, max(4, n // len(ctrl)), endpoint=False)
    b = np.stack([(1 - t) ** 3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3], 1) / 6
    segs = [b @ ctrl[[(i - 1) % len(ctrl), i, (i + 1) % len(ctrl), (i + 2) % len(ctrl)]]
            for i in range(len(ctrl))]
    return np.concatenate(segs)


def region(spline, box, size):
    """Fill one closed spline, every sample clamped to `box` (the core invariant)."""
    pts = spline.get("control_points") or []
    if len(pts) < 3:
        return np.zeros(size[::-1], bool)
    x1, y1, x2, y2 = clamp(box, [0, 0, *size], size)
    poly = closed_bspline(pts, int(spline.get("degree", 3)), int(2 * (x2 - x1 + y2 - y1)) + 64)
    poly = np.column_stack([poly[:, 0].clip(x1, x2), poly[:, 1].clip(y1, y2)])
    img = Image.new("L", size, 0)
    ImageDraw.Draw(img).polygon([tuple(p) for p in poly], fill=255)
    return np.array(img) > 0


def clamp(box, outer, size):
    x1, y1, x2, y2 = map(float, box)
    x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
    return [max(x1, outer[0], 0), max(y1, outer[1], 0),
            min(x2, outer[2], size[0]), min(y2, outer[3], size[1])]


def base_mask(inst, size):
    m = np.zeros(size[::-1], bool)
    for s in inst.get("splines", []):
        if s.get("role", "outer") != "hole":
            m |= region(s, inst["box"], size)
    for s in inst.get("splines", []):
        if s.get("role") == "hole":
            m &= ~region(s, inst["box"], size)
    return m


def apply_pass(mask, lock, fixes, size):
    """Signed soft-lock compose: negatives first, then positives. A pixel an
    earlier pass committed resists being flipped back (anti-oscillation)."""
    for sign in (-1, 1):
        for f in fixes:
            if (f.get("type") == "negative") != (sign < 0):
                continue
            r = np.zeros(size[::-1], bool)
            for s in f.get("splines", []):
                r |= region(s, f["box"], size)
            free, agree = r & (lock == 0), r & (np.sign(lock) == sign)
            oppose = r & (np.sign(lock) == -sign)
            left = np.abs(lock) - LOCK_ALPHA
            flip, keep = oppose & (left <= 0), oppose & (left > 0)
            lock[keep] = np.sign(lock[keep]) * left[keep]
            lock[agree] += sign
            mask[free | agree | flip] = sign > 0
            lock[free | flip] = sign
    return mask, lock


def replay(state, size):
    insts = state["instances"]
    masks = [base_mask(i, size) for i in insts]
    locks = [np.zeros(size[::-1], np.float32) for _ in insts]
    by_id = {i["id"]: k for k, i in enumerate(insts)}
    union_hist = [np.any(masks, 0) if masks else np.zeros(size[::-1], bool)]
    for fixes in state.get("passes", []):
        for k, inst in enumerate(insts):
            mine = []
            for f in fixes:
                if by_id.get(f.get("instance_id", insts[0]["id"])) == k:
                    b = clamp(f["box"], inst["box"], size)
                    if b[2] - b[0] >= 1 and b[3] - b[1] >= 1:
                        mine.append({**f, "box": b})
            masks[k], locks[k] = apply_pass(masks[k], locks[k], mine, size)
        union_hist.append(np.any(masks, 0))
    return masks, union_hist


def render(img, masks, insts, clean):
    arr = np.asarray(img).astype(float)
    union = np.any(masks, 0) if masks else np.zeros(arr.shape[:2], bool)
    arr[union] = (1 - TINT_ALPHA) * arr[union] + TINT_ALPHA * TINT
    inner = union.copy()
    for _ in range(2):  # 2px red contour (4-neighbour erosion)
        p = np.pad(inner, 1)
        inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    arr[union & ~inner] = [235, 30, 30]
    out = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    if not clean:
        d = ImageDraw.Draw(out)
        for i in insts:
            d.rectangle(i["box"], outline=(255, 210, 0), width=2)
            x, y = i["box"][:2]
            d.rectangle([x, y, x + 14, y + 14], fill=(255, 210, 0))
            d.text((x + 3, y + 1), str(i["id"]), fill=(0, 0, 0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("state")
    ap.add_argument("-o", "--overlay")
    ap.add_argument("--mask-out")
    ap.add_argument("--clean", action="store_true", help="overlay without boxes")
    a = ap.parse_args()

    state = json.loads(Path(a.state).read_text())
    src = Path(state["image"])
    if not src.is_absolute():
        src = Path(a.state).parent / src
    img = work_image(src)
    size = img.size
    insts = state.get("instances", [])
    masks, hist = replay(state, size)

    box_area = np.zeros(size[::-1], bool)
    for i in insts:
        x1, y1, x2, y2 = (int(round(v)) for v in clamp(i["box"], [0, 0, *size], size))
        box_area[y1:y2, x1:x2] = True
    print(f"work image {size[0]}x{size[1]} (all coordinates in these pixels)")
    for i, m in zip(insts, masks):
        print(f"instance {i['id']}: {m.mean() * 100:.2f}% of image")
    if len(hist) > 1:
        d = np.logical_xor(hist[-1], hist[-2]).sum() / max(1, box_area.sum())
        print(f"pass {len(hist) - 1} changed {d * 100:.2f}% of the box area")

    if a.overlay:
        render(img, masks, insts, a.clean).save(a.overlay)
        print(f"overlay -> {a.overlay}")
    if a.mask_out:
        orig = Image.open(src).size
        m = Image.fromarray((hist[-1] * 255).astype(np.uint8)).resize(orig, Image.NEAREST)
        m.save(a.mask_out)
        print(f"mask ({orig[0]}x{orig[1]}) -> {a.mask_out}")


if __name__ == "__main__":
    sys.exit(main())
