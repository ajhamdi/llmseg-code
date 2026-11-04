---
title: LLMSeg
emoji: ✂️
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.30.0
app_file: app.py
pinned: true
license: mit
short_description: Segment anything you can describe, with any multimodal LLM
tags:
  - segmentation
  - multimodal
  - vlm
  - zero-shot
---

# LLMSeg demo

Training-free text-prompted segmentation: a multimodal LLM detects, traces B-spline
outlines, and corrects its own mask. Paste a key for Gemini, OpenRouter, OpenAI or
Anthropic (used for that request only), upload an image and describe what to segment.

Code: https://github.com/ajhamdi/llmseg-code · Paper: https://arxiv.org/abs/2610.29409

## Run it yourself

```bash
pip install "llmseg[demo] @ git+https://github.com/ajhamdi/llmseg-code"
python demo/app.py           # from a clone; or copy app.py anywhere
```

## Deploy your own Space

Create a Gradio Space, then upload `app.py`, `requirements.txt`, this `README.md`
and the `examples/` folder. Optionally add `GEMINI_API_KEY` as a Space secret so
visitors can try it without a key (you pay for their calls).
