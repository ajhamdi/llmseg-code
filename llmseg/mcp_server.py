"""MCP server: expose LLMSeg as a tool to any MCP client (Claude Code, Claude Desktop,
Cursor, Codex, ...). Install with ``pip install "llmseg[mcp] @ git+https://github.com/ajhamdi/llmseg-code"``,
then register it, e.g.

    claude mcp add llmseg -- python -m llmseg.mcp_server
    claude mcp add llmseg -e GEMINI_API_KEY=... -- python -m llmseg.mcp_server --model gemini-3.8-flash
    claude mcp add llmseg -- python /path/to/llmseg-code/mcp_server.py      # from a clone

The server speaks stdio. The vision model it calls is chosen exactly as on the
command line (``--model``, ``--provider``, ``--base-url``, or the first API key set).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import llm
from .api import segment

SERVER_DEFAULTS: dict = {}


def segment_image(image_path: str, query: str, out_dir: str = "", iterations: int = 2,
                  model: str = "", export_svg: bool = True) -> dict:
    """Segment every instance of `query` in the image at `image_path`.

    Args:
        image_path: absolute path of a local image file.
        query: what to segment, in plain language ("the cat", "all taxis",
            "the cup most likely to be used next").
        out_dir: where to write the masks and overlays (default: <image dir>/llmseg_<stem>).
        iterations: refinement passes (0 = fastest, 8 = the paper's setting).
        model: vision model override (default: the server's model).
        export_svg: also write the outline as mask.svg.

    Returns the final mask / overlay paths, the coverage and every instance's label, box and area.
    """
    image = Path(image_path).expanduser()
    out = Path(out_dir).expanduser() if out_dir else image.parent / f"llmseg_{image.stem}"
    res = segment(image, query, model or SERVER_DEFAULTS.get("model"), iterations=int(iterations),
                  out_dir=out, provider=SERVER_DEFAULTS.get("provider", "auto"),
                  base_url=SERVER_DEFAULTS.get("base_url"))
    files = {"mask": str(res.out_dir / "rec_mask.png" if (res.out_dir / "rec_mask.png").exists()
                         else res.out_dir / "seg_mask.png"),
             "overlay": str(res.out_dir / "recseg.png" if (res.out_dir / "recseg.png").exists()
                            else res.out_dir / "seg.png"),
             "instances_json": str(res.out_dir / "instances.json")}
    if export_svg:
        files["svg"] = str(res.save_svg(res.out_dir / "mask.svg"))
    return {"query": query, "model": res.model, "width": res.width, "height": res.height,
            "coverage_pct": round(100.0 * float(res.mask.mean()), 2),
            "instances": [{"id": i.id, "label": i.label, "confidence": i.confidence,
                           "box_xyxy": [round(v, 1) for v in i.box], "area_px": int(i.mask.sum())}
                          for i in res.instances],
            "files": files, "usage": res.usage}


def build_server():
    try:
        from mcp.server.mcpserver import MCPServer as Server   # mcp >= 2
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server   # mcp 1.x
        except ImportError as exc:  # pragma: no cover
            raise SystemExit('the MCP server needs the mcp package: pip install mcp') from exc
    server = Server("llmseg")
    server.tool()(segment_image)
    return server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LLMSeg MCP server (stdio)")
    ap.add_argument("--model", default=None, help="default vision model for the tool")
    ap.add_argument("--provider", default="auto", choices=("auto", *llm.PROVIDERS))
    ap.add_argument("--base-url", default=None, help="local OpenAI-compatible server (implies --provider local)")
    args = ap.parse_args(argv)
    SERVER_DEFAULTS.update(model=args.model, provider=args.provider, base_url=args.base_url)
    build_server().run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
