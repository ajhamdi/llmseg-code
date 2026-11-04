# Contributing to LLMSeg

Thanks for helping. Bug reports, bad-mask examples, new provider support and prompt
improvements are all welcome.

## Setup

```bash
git clone https://github.com/ajhamdi/llmseg-code.git
cd llmseg-code
pip install -e ".[dev]"
python -m pytest            # offline: no API key, no network
```

## Where things live

| file | what |
|---|---|
| `llmseg/pipeline.py` | the three stages and the command line |
| `llmseg/prompts.py` | every prompt the model sees |
| `llmseg/llm.py` | provider calls, JSON repair, per-model coordinate conventions |
| `llmseg/geometry.py` | B-splines, box confinement, mask composition, overlays |
| `llmseg/api.py`, `llmseg/export.py` | Python API, SVG / polygon / COCO export |
| `llmseg/mcp_server.py`, `skills/llmseg/` | agent integrations |
| `demo/app.py` | Gradio demo / Hugging Face Space |
| `evals/` | benchmark harness (see EVALUATION.md) |

## Guidelines

- **Geometry and parsing changes need an offline test** in `tests/test_offline.py`. The
  scripted `_fake_model` there runs the whole pipeline without a provider.
- **Prompt changes need evidence.** Model replies are stochastic, so include before/after
  numbers on a benchmark subset (for example `python evals/run_reasonseg.py --n 50`) and
  the model you used, not a single image.
- **New model families:** if a model answers on a normalized grid or with y-first boxes,
  add it to `is_normalized_grid_model` / `is_yfirst_box_model` in `llmseg/llm.py`, with a test.
- Keep every coordinate stored or passed between stages in absolute pixels, `[x1, y1, x2, y2]`.
- Never commit API keys; `.env` is git-ignored.
