# Changelog

## 1.1.0 (2026-10)

- **Installable from GitHub**: `pip install "llmseg @ git+https://github.com/ajhamdi/llmseg-code"` gives a Python API
  (`llmseg.segment(image, "the cat")`) and `python -m llmseg`. The core modules moved into
  `llmseg/`; `python pipeline.py` keeps working.
- **Local models**: new `local` provider for any OpenAI-compatible server (vLLM, SGLang,
  Ollama, LM Studio, llama.cpp) via `--base-url`; tested with Qwen3-VL-8B on vLLM.
- **Exports**: `--export svg,polygons,coco` writes the final mask as vector paths,
  polygon rings and COCO annotations.
- **`--fast` preset**: 2 refinement passes (at most 6 model calls per image).
- **Usage accounting**: calls, input/output tokens and model time are logged and stored
  under `usage` in `seg.json` / `recseg.json`.
- **Gradio demo** (`demo/`, deployable as a Hugging Face Space), **Colab notebook**,
  **MCP server** (`python -m llmseg.mcp_server`) and the **agent skill** (`skills/llmseg`).
- CI, issue templates, contributing guide, citation file.

## 1.0.0 (2026-10)

- Initial release with the paper: the 3-stage pipeline, four API providers, the 16 toy
  images and the full evaluation harness.
