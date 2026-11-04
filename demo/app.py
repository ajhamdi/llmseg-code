"""LLMSeg web demo (Gradio). Runs locally or as a Hugging Face Space.

    pip install "llmseg[demo] @ git+https://github.com/ajhamdi/llmseg-code"     # or in a clone: pip install -e ".[demo]"
    python demo/app.py                 # http://localhost:7860

Bring your own key: the key typed in the page is used for that request only and is
never stored or logged. A Space owner can instead set GEMINI_API_KEY (or any other
provider key) as a Space secret, which is used when the key box is left empty.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE.parent / "llmseg").is_dir():          # running from a clone without installing
    sys.path.insert(0, str(HERE.parent))

import gradio as gr  # noqa: E402

import llmseg  # noqa: E402
from llmseg import export as X  # noqa: E402
from llmseg import llm  # noqa: E402

PROVIDERS = {
    "Gemini API": ("gemini", llm.DEFAULT_MODELS["gemini"]),
    "OpenRouter": ("openrouter", llm.DEFAULT_MODELS["openrouter"]),
    "OpenAI": ("openai", llm.DEFAULT_MODELS["openai"]),
    "Anthropic": ("anthropic", llm.DEFAULT_MODELS["anthropic"]),
    "Local server (OpenAI-compatible)": ("local", ""),
}
EXAMPLE_DIRS = (HERE / "examples", HERE.parent / "data" / "toy")
EXAMPLES = [("cat.jpg", "the cat"), ("taxis.jpeg", "the taxi"), ("kingfisher.jpg", "the bird"),
            ("bananas.jpeg", "the bananas"), ("donut.jpeg", "the donut"), ("clock.jpeg", "the clock")]
# Local servers only make sense on a machine you run the demo on.
ON_SPACE = bool(os.getenv("SPACE_ID"))


def _examples():
    rows = []
    for name, query in EXAMPLES:
        path = next((d / name for d in EXAMPLE_DIRS if (d / name).exists()), None)
        if path:
            rows.append([str(path), query])
    return rows


def on_provider(choice):
    provider, model = PROVIDERS[choice]
    local = provider == "local"
    return (gr.update(value=model, placeholder="e.g. Qwen/Qwen3-VL-8B-Instruct" if local else ""),
            gr.update(visible=local))


def run(image, query, provider_choice, model, api_key, base_url, iterations):
    if not image:
        raise gr.Error("Upload an image first.")
    if not (query or "").strip():
        raise gr.Error("Type what to segment, e.g. 'the cat'.")
    provider, default_model = PROVIDERS[provider_choice]
    model = (model or "").strip() or default_model or None
    if provider == "local" and ON_SPACE:
        raise gr.Error("Local servers are only reachable when you run the demo on your own machine.")
    if provider != "local" and not (api_key or llm.api_key(provider)):
        raise gr.Error(f"Paste an API key for {provider_choice} (used for this request only).")
    out = Path(tempfile.mkdtemp(prefix="llmseg_demo_"))
    try:
        res = llmseg.segment(image, query.strip(), model, provider=provider, api_key=api_key or None,
                             base_url=(base_url or None) if provider == "local" else None,
                             iterations=int(iterations), out_dir=out)
    except Exception as exc:  # noqa: BLE001 (show any provider error in the page)
        raise gr.Error(str(exc)[:500]) from exc
    finally:
        llm.configure(api_keys={})                  # never keep a visitor's key around
    files = [str(res.save_mask(out / "mask.png")), *map(str, X.export_dir(out, X.FORMATS))]
    steps = [(str(p), "stage 2" if i == 0 else f"pass {i}") for i, p in enumerate(res.steps())]
    summary = {"instances": [{"id": i.id, "label": i.label, "confidence": i.confidence,
                              "box": [round(v) for v in i.box], "area_px": int(i.mask.sum())}
                             for i in res.instances],
               "coverage_pct": round(100 * float(res.mask.mean()), 2),
               "model": res.model, "usage": res.usage}
    return res.overlay(), steps, files, json.dumps(summary, indent=2)


def build() -> gr.Blocks:
    with gr.Blocks(title="LLMSeg") as demo:
        gr.Markdown(
            "# LLMSeg: segment anything you can describe, with any multimodal LLM\n"
            "No training, no segmentation model: the LLM detects, traces B-spline outlines, then "
            "corrects its own mask over a few look-and-fix passes. "
            "[Paper](https://arxiv.org/abs/2610.29409) · [Code](https://github.com/ajhamdi/llmseg-code) · "
            "[Website](https://abdullahamdi.com/llmseg)")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="filepath", label="Image", height=360)
                query = gr.Textbox(label="What to segment",
                                   placeholder="the cat · all taxis · the cup most likely to be used next")
                with gr.Row():
                    provider = gr.Dropdown(list(PROVIDERS), value="Gemini API", label="Provider")
                    model = gr.Textbox(value=PROVIDERS["Gemini API"][1], label="Model")
                api_key = gr.Textbox(type="password", label="API key (used for this request only, never stored)",
                                     placeholder="leave empty to use the server's key, if it has one")
                base_url = gr.Textbox(value=llm.LOCAL_BASE_URL, label="Local server URL", visible=False)
                iterations = gr.Slider(0, 8, value=2, step=1, label="Refinement passes "
                                       "(0 = fastest; 8 = paper setting)")
                go = gr.Button("Segment", variant="primary")
            with gr.Column(scale=1):
                overlay = gr.Image(label="Result", height=360)
                steps = gr.Gallery(label="Refinement passes", columns=4, height=180)
                files = gr.File(label="Downloads: mask PNG, SVG outline, polygons, COCO", file_count="multiple")
                info = gr.Code(label="Instances", language="json")
        gr.Examples(_examples(), inputs=[image, query])
        provider.change(on_provider, provider, [model, base_url])
        go.click(run, [image, query, provider, model, api_key, base_url, iterations],
                 [overlay, steps, files, info])
    # One request at a time: provider settings are process-wide.
    return demo.queue(default_concurrency_limit=1)


if __name__ == "__main__":
    build().launch()
