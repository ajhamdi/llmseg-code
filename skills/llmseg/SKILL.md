---
name: llmseg
description: Segment objects in an image from a text query (e.g. "the cat", "all taxis", "the person holding the umbrella") with no segmentation model, using your own vision plus a tiny numpy+Pillow rasterizer. You detect boxes, trace each object with closed B-splines, then fix the mask over up to 8 look-and-correct passes on a rendered overlay. Use this whenever the user wants a segmentation mask, cutout, object outline, binary mask, or pixel-accurate region for something in an image, even if they do not say "segment".
---

# llmseg: segment by looking, tracing, and correcting

You are the vision model. `seg.py` (next to this file) only turns your JSON into a
mask and an overlay image you can look at. Requires `numpy` and `pillow`.

```bash
python <skill-dir>/seg.py state.json -o overlay.png [--mask-out mask.png] [--clean]
```

Each run replays the whole `state.json` (schema in the script docstring), prints
the **work image size**, per-instance coverage, and how much the last pass changed.
Coordinates are always **absolute pixels of the work image** (input resized to a long
side of at most 1000 px), origin top-left, boxes `[x1, y1, x2, y2]`, points `[x, y]`.
Read coordinates off `overlay.png`, never off the original. `--mask-out` writes the
mask at the original resolution.

Why this works: every spline sample is clamped to its instance box, so mistakes
can't leak elsewhere, and small local outlines inside tight boxes come out much
more accurate than one big outline. The quality is bounded by your boxes, so
make them roomy.

## Step 1: detect

Write `state.json` with `"image"`, `"instances"` (boxes only, empty `splines`),
`"passes": []`. Run `seg.py` to get the work size and an overlay with yellow boxes.

- One entry per DISTINCT instance matching the query, ids `0..N-1` in reading order.
  No duplicate or nested boxes for the same object.
- Make each box LARGE enough to fully contain the instance with generous margin
  (ears, tails, tips, soft edges). Anything outside the box can never be recovered.
- Before tracing, note each instance's shape to yourself: silhouette, protruding
  parts, concavities, how many separate pieces, any see-through holes.
- Check the overlay: fix boxes that clip the object or are clearly misplaced.

## Step 2: segment (base outline)

Fill each instance's `splines` in one go.

- Choose ONE degree for all instances: `1` (closed polyline, points ON the edge,
  denser at corners) for angular/straight-edged objects; `3` (cubic B-spline,
  control polygon, push points slightly OUTWARD since the curve sits inside it)
  for organic/rounded ones.
- 16 to 64 control points per loop, ordered around the outline. More for
  intricate outlines, fewer for simple ones; under-sampling a complex outline is
  worse than a few extra points.
- One `"role": "outer"` loop per visible connected piece, plus one `"role": "hole"`
  loop per hole you can see through.
- Follow the parts you noted: protrusions, notches, corners.
- An instance whose box turns out empty can keep `splines: []`.

Render the overlay and look at it: cyan tint = mask, red line = mask boundary.

## Step 3: refine (up to 8 passes)

Each pass: look at the latest overlay, compare the RED outline against the TRUE
object edge visible through the light tint, then append ONE list to `"passes"`:

```json
[{"type": "positive", "instance_id": 0, "box": [x1, y1, x2, y2],
  "splines": [{"degree": 3, "control_points": [[x, y], ...]}]}]
```

- `positive`: object pixels NOT covered (missed tip, limb, protrusion). The
  spline outlines the region to ADD.
- `negative`: covered pixels that are background (bleed, gaps between legs). The
  spline outlines the region to REMOVE.
- Check BOTH directions along the whole outline; a pass may be all one type.
- Focus box inside its instance box, ROOMY enough to fully enclose the error
  region with margin; anchor its edges on real image features, not the tint.
- 1 to 6 boxes per instance per pass; with several instances check every one,
  not just the worst.
- 4 to 12 control points per loop (fewer for a simple bump or sliver), all inside
  the focus box. Overlap the existing mask a little on positives so the patch joins.
- Only flag areas CLEARLY wrong. Pixels fixed in earlier passes resist being
  flipped back, so don't re-litigate them.

Re-run `seg.py` after every pass and look at the new overlay. **Stop early** when
you find nothing clearly wrong, or the last pass changed under ~0.5% of the box
area twice in a row. Never exceed 8 passes.

Finish with `--mask-out mask.png` (and `--clean -o final.png` for a box-free
overlay) and report the coverage.
