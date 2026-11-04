<div align="center">

# LLMSeg: Training-Free Text-Prompted Image Segmentation with B-Splines

**Abdullah Hamdi**

King Abdullah University of Science and Technology (KAUST)

[![Website](https://img.shields.io/badge/website-llmseg-2ea44f.svg)](https://abdullahamdi.com/llmseg)
[![Paper](https://img.shields.io/badge/arXiv-2610.29409-b31b1b.svg)](https://arxiv.org/abs/2610.29409)
[![Papers with Code: SOTA on ReasonSeg](https://paperswithcode.co/api/v1/papers/2610.29409/leaderboard-badge.svg?eval=46477&live=1)](https://paperswithcode.co/api/v1/papers/2610.29409/leaderboard-badge-link?eval=46477)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ajhamdi/llmseg-code/blob/main/notebooks/quickstart.ipynb)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-demo-yellow.svg)](https://huggingface.co/spaces/ajhamdi/llmseg)
<br>
[![tests](https://github.com/ajhamdi/llmseg-code/actions/workflows/tests.yml/badge.svg)](https://github.com/ajhamdi/llmseg-code/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Providers](https://img.shields.io/badge/models-Gemini%20%7C%20Claude%20%7C%20GPT%20%7C%20OpenRouter%20%7C%20local-6f42c1.svg)](#models-and-api-keys)

<img src="assets/teaser.png" width="95%">

**Segment anything you can describe, with any multimodal LLM.**

</div>

LLMSeg turns an off-the-shelf multimodal LLM into a text-prompted image segmenter, **with no
training, no segmentation head and no mask decoder**. The model is only ever asked for
coordinates (boxes and B-spline control points) as JSON; everything else (parsing, box
confinement, rasterization, mask composition, stopping) is deterministic code.

- **Reasoning, not just naming.** Queries like *"the container most likely to be used next for
  pouring hot water"* work, because the LLM that reads the query is the one that draws the mask.
  On ReasonSeg it reaches **71.5 cIoU vs 9.9 for SAM 3** on the same items.
- **Any model, one line.** Gemini, Claude, GPT, anything on OpenRouter, or an open model on
  your own GPU. Swap with `--model`; better LLMs give better masks with no retraining.
- **Vector output.** Masks are filled B-spline loops, so they export as clean SVG paths,
  polygons and COCO annotations, not just a PNG.
- **Self-correcting.** The model looks at its own overlay, marks what is missing or leaking with
  focus boxes, and patches it, for up to 8 passes.

## News

- **[Oct 2026]** v1.1: pip install from GitHub, Python API, local models via any OpenAI-compatible
  server, SVG / COCO export, web demo, Colab, MCP server and agent skill. See the [changelog](CHANGELOG.md).
- **[Oct 2026]** 🚀 Code and [paper](#citation) released, with the [project website](https://abdullahamdi.com/llmseg).

## Try it

| | |
|---|---|
| **In your browser** | [Hugging Face Space](https://huggingface.co/spaces/ajhamdi/llmseg): upload an image, type a query, bring your own key |
| **In a notebook** | [Colab quickstart](https://colab.research.google.com/github/ajhamdi/llmseg-code/blob/main/notebooks/quickstart.ipynb): free Gemini key, three cells |
| **On your machine** | `pip install "llmseg @ git+https://github.com/ajhamdi/llmseg-code"`, then `python -m llmseg photo.jpg "the cat"` |

A free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) is enough for all three.

## Examples

Reasoning (ReasonSeg) and referring (RefCOCO/+/g) queries; the text is the whole prompt.

<table>
<tr>
<td width="33%" align="center"><img src="assets/examples/letters_recseg.jpg" width="100%"><br><sub><i>"What object in the picture could be used as a visual aid for learning about letters and words?"</i></sub></td>
<td width="33%" align="center"><img src="assets/examples/teabowl_recseg.jpg" width="100%"><br><sub><i>"What container in the picture is most likely to be used next for pouring hot water to make tea?"</i></sub></td>
<td width="33%" align="center"><img src="assets/examples/speed_recseg.jpg" width="100%"><br><sub><i>"the places where the driver can observe the speed"</i></sub></td>
</tr>
<tr>
<td width="33%" align="center"><img src="assets/examples/refcocog_keyboard_ours.jpg" width="100%"><br><sub><i>"the gray keyboard with the touch pad"</i></sub></td>
<td width="33%" align="center"><img src="assets/examples/refcocoplus_broccoli_ours.jpg" width="100%"><br><sub><i>"longest stem of broccoli"</i></sub></td>
<td width="33%" align="center"><img src="assets/examples/refcocoplus_toast_ours.jpg" width="100%"><br><sub><i>"toasted darker larger half"</i></sub></td>
</tr>
</table>

Semantic segmentation (Cityscapes): one query names all 19 classes and the model labels every region.

<table>
<tr>
<td width="50%" align="center"><img src="assets/examples/city_b_rec.jpg" width="100%"></td>
<td width="50%" align="center"><img src="assets/examples/city_c_rec.jpg" width="100%"></td>
</tr>
</table>

**Rare domains** (RF-100VL): medical scans, aerial imagery and documents, where a segmenter trained
on natural images has little to go on. The prompt is the dataset's category name, verbatim.

<table>
<tr><th></th><th>Input</th><th>SAM 3</th><th>LLMSeg</th></tr>
<tr>
<td><sub>MRI<br><i>"pituitary"</i></sub></td>
<td><img src="assets/domains/mri_input.jpg" width="100%"></td>
<td><img src="assets/domains/mri_sam3.jpg" width="100%"></td>
<td><img src="assets/domains/mri_ours.jpg" width="100%"></td>
</tr>
<tr>
<td><sub>Aerial<br><i>"dump truck"</i></sub></td>
<td><img src="assets/domains/dumptruck_input.jpg" width="100%"></td>
<td><img src="assets/domains/dumptruck_sam3.jpg" width="100%"></td>
<td><img src="assets/domains/dumptruck_ours.jpg" width="100%"></td>
</tr>
<tr>
<td><sub>Document<br><i>"table"</i></sub></td>
<td><img src="assets/domains/invoice_input.jpg" width="100%"></td>
<td><img src="assets/domains/invoice_sam3.jpg" width="100%"></td>
<td><img src="assets/domains/invoice_ours.jpg" width="100%"></td>
</tr>
</table>

More examples, with interactive input / result sliders, are on the [website](https://abdullahamdi.com/llmseg).

## Results at a glance

LLMSeg with Gemini-3.7-Flash (T = 8 refinement passes) vs SAM 3 on the same items. Full table in
[EVALUATION.md](EVALUATION.md#main-results), baselines and ablations in the paper.

| benchmark | metric | **LLMSeg** | SAM 3 |
|---|---|---|---|
| ReasonSeg val / test | cIoU | **71.5 / 65.8** | 9.9 / 11.3 |
| RefCOCO val / testA / testB | cIoU | **71.2 / 73.8 / 76.0** | 42.0 / 42.8 / 44.2 |
| RefCOCOg val / test | cIoU | **70.9 / 74.5** | 40.0 / 39.7 |
| RF-100VL (rare domains) | AP0 | **31.4** | 14.2 |
| ODinW13 | AP0 | **57.2** | 51.5 |
| COCO | cgF1 / mask AP | **56.1** / 50.5 | 52.4 / **59.2** |
| Cityscapes | mIoU | 53.3 | **63.7** |

**When to use which.** Use LLMSeg when the query needs *understanding*: reasoning, relations
("the second cup from the left"), attributes, unusual domains or jargon. Use SAM 3 when you
need pixel-tight boundaries on common categories at high throughput: it is a dedicated mask
decoder that answers in one GPU forward pass, while LLMSeg makes several LLM calls per image. They also
combine well: LLMSeg's boxes and labels can seed any box-prompted segmenter.

## How it works

<img src="assets/pipeline.png" width="100%">

1. **Detect.** The LLM returns one box per matching instance, with a short description of its shape.
2. **Segment.** In one call, the LLM traces every instance as closed B-splines; code rasterizes
   them, clamped to each instance's box so nothing can leak outside it.
3. **Refine.** The LLM looks at the rendered overlay, marks regions to add or remove with small
   focus boxes, and traces a patch inside each one. A soft lock stops pixels from flipping back
   and forth, and the loop stops early once the mask stops changing.

## Installation

Python 3.10 or newer.

Straight from GitHub (gives you `import llmseg` and `python -m llmseg` anywhere):

```bash
pip install "llmseg @ git+https://github.com/ajhamdi/llmseg-code"
pip install "llmseg[demo] @ git+https://github.com/ajhamdi/llmseg-code"      # + the Gradio web demo
pip install "llmseg[mcp] @ git+https://github.com/ajhamdi/llmseg-code"       # + the MCP server for agents
```

Or from a clone (needed for the evaluation harness and the toy images):

```bash
git clone https://github.com/ajhamdi/llmseg-code.git
cd llmseg-code
pip install -e ".[evals]"           # or: pip install -r requirements.txt -r requirements-evals.txt
```

With [uv](https://docs.astral.sh/uv/): `uv sync` (add `--extra evals` for everything), then prefix commands with `uv run`.

## Quick start

### Command line

```bash
python pipeline.py data/toy/cat.jpg "the cat"                       # first provider with a key set
python pipeline.py data/toy/taxis.jpeg "the taxi" --model gemini-3.8-flash
python pipeline.py data/toy/dog.jpeg "the dog" --model claude-sonnet-5-5
python pipeline.py data/toy/car.jpg "the car" --model gpt-5.6-terra
python pipeline.py data/toy/clock.jpeg "the clock" --model google/gemini-3.8-flash   # OpenRouter
python pipeline.py data/toy/donut.jpeg "the donut" --fast --export svg,polygons,coco # + vector outputs
```

After a pip install from GitHub, `python -m llmseg ...` is the same command. The final mask is
`<out-dir>/rec_mask.png` (default `output/<image stem>/`), next to the per-stage JSON records and
overlays. Useful options:

| option | effect |
|---|---|
| `--iterations T` | refinement budget (default 8, the paper's setting; `0` stops after stage 2) |
| `--fast` | T = 2: at most 6 model calls per image |
| `--export svg,polygons,coco` | also write `mask.svg`, `polygons.json`, `coco.json` |
| `--max-instances N` | keep the N most confident instances |
| `--base-url URL` | use a local OpenAI-compatible server ([below](#run-it-on-your-own-gpu)) |
| `--topology`, `--refine-box`, `--no-postprocess` | the paper's ablation switches (all off by default) |

See `python pipeline.py --help` for the rest.

### Python

```python
import llmseg

result = llmseg.segment("data/toy/taxis.jpeg", "the taxi", iterations=2)

result.mask                         # (H, W) bool, union of all instances
for inst in result.instances:       # id, label, confidence, box [x1, y1, x2, y2], mask
    print(inst.label, inst.confidence, inst.box, inst.mask.sum())

result.save_mask("taxi_mask.png")
result.save_svg("taxi.svg")         # vector outline
coco = result.to_coco()             # COCO annotations: polygons + RLE + bbox + score
result.overlay().show()             # PIL image of the final overlay
result.steps()                      # overlay after stage 2 and after each refinement pass
result.usage                        # {'calls', 'input_tokens', 'output_tokens', 'seconds'}
```

`image` can be a path, a `PIL.Image` or a numpy array. Every command line option is a keyword
argument (`model=`, `provider=`, `base_url=`, `api_key=`, `iterations=`, `max_instances=`, ...).

### Vector and dataset exports

The outlines are smooth curves, so the masks vectorize cleanly:

- **`mask.svg`**: one `<path>` per instance, holes kept, scales to any size (browser, Figma, Inkscape).
- **`polygons.json`**: per instance label, confidence, box and polygon rings in pixels.
- **`coco.json`**: a COCO dataset dict (polygons + RLE) ready for CVAT, Label Studio or FiftyOne.
  Running LLMSeg over a folder is a quick way to pre-label a new dataset.

## Models and API keys

You need **one** key. Put it in a `.env` file (copy `.env.example`) or export it:

| provider | environment variable | example `--model` |
|---|---|---|
| Google Gemini API | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `gemini-3.8-flash`, `gemma-4-31b-it` |
| OpenRouter | `OPENROUTER_API_KEY` | `google/gemini-3.8-flash`, `qwen/qwen3-vl-235b-a22b-instruct` |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5`, `claude-opus-5-5` |
| OpenAI | `OPENAI_API_KEY` | `gpt-5.6-terra` |
| your own server | none | any model it serves, see below |

The provider is inferred from the model name: a slug containing `/` goes to OpenRouter,
`gemini-*` / `gemma-*` to the Gemini API, `claude-*` to Anthropic, `gpt-*` / `o<digit>*` to OpenAI.
Force it with `--provider {gemini,anthropic,openai,openrouter,local}`. If you omit `--model`, the first
provider with a key set (in the order Gemini, OpenRouter, OpenAI, Anthropic) is used with its
default model from the table.

Prompts, parsers and geometry are identical for every provider. What differs is handled per model
family in `llmseg/llm.py`: Gemini, Gemma and Qwen-VL answer on their native 0-1000 grid (Gemini and
Gemma with their native `box_2d = [ymin, xmin, ymax, xmax]` layout), every other model answers in
pixels, and all replies are converted to absolute pixels before any other code sees them.

### Run it on your own GPU

Any server that speaks the OpenAI Chat Completions API with image input works: vLLM, SGLang,
Ollama, LM Studio or llama.cpp. Start the server, then point LLMSeg at it with `--base-url`
(no API key needed; without `--model`, the server's first model is used):

```bash
# vLLM (on a 24 GB card, use the 4-bit google/gemma-4-31B-it-qat-w4a16-ct)
vllm serve google/gemma-4-31B-it --max-model-len 16384
python pipeline.py photo.jpg "the cat" --base-url http://localhost:8000/v1

# Ollama
ollama pull <vision-model>
python pipeline.py photo.jpg "the cat" --base-url http://localhost:11434/v1 --model <vision-model>
```

```python
llmseg.segment("photo.jpg", "the cat", base_url="http://localhost:8000/v1")
```

Mask quality follows the model: tracing an outline as control points is much harder than
naming or boxing an object, so use the largest vision model your GPU fits (for example Gemma 4
31B or a large Qwen-VL). Gemma and Qwen-VL coordinate conventions are recognized from the model
name, as above. `LLMSEG_BASE_URL` sets the default URL; `LLMSEG_API_KEY` is sent if your server
needs one. For local servers LLMSeg caps replies at `LLMSEG_LOCAL_MAX_TOKENS` (6000) and sends
`presence_penalty=LLMSEG_LOCAL_PRESENCE_PENALTY` (1.5, Qwen's recommendation for its VL models)
to stop runaway, repetitive point lists.

## Use it from AI agents

**Agent skill (no API key).** [`skills/llmseg`](skills/) teaches a coding agent such as Claude Code
to run the detect, trace, refine loop *itself*, with a tiny numpy + Pillow rasterizer:

```bash
cp -r skills/llmseg ~/.claude/skills/
# then ask: "segment the dog in photo.jpg and save the mask"
```

**MCP server.** Exposes a `segment_image` tool, backed by the full pipeline and any model above,
to Claude Code, Claude Desktop, Cursor and other MCP clients:

```bash
pip install "llmseg[mcp] @ git+https://github.com/ajhamdi/llmseg-code"
claude mcp add llmseg -e GEMINI_API_KEY=your-key -- python -m llmseg.mcp_server
claude mcp add llmseg-local -- python -m llmseg.mcp_server --base-url http://localhost:8000/v1
# from a clone instead: claude mcp add llmseg -- python /path/to/llmseg-code/mcp_server.py
```

## Web demo

```bash
pip install "llmseg[demo] @ git+https://github.com/ajhamdi/llmseg-code"     # or, in a clone: pip install -e ".[demo]"
python demo/app.py                  # http://localhost:7860
```

Upload an image, pick a provider (or a local server), paste a key (used for that request only,
never stored) and get the overlay, every refinement pass, and the PNG / SVG / polygon / COCO
downloads. `demo/` is also a ready-to-deploy Hugging Face Space; see [demo/README.md](demo/README.md).

## Cost and speed

Each image costs at most **2T + 2 model calls** (one detect, one trace, at most two per refinement
pass); early stopping usually ends well before T. With `--fast` that is at most 6 calls, and
`--iterations 0` is 2 calls. A call usually takes seconds to a minute, depending on the model and
the number of instances. Every run logs its calls, input / output tokens and model time, and stores
them under `usage` in `seg.json` / `recseg.json` (and `result.usage` in Python), so the cost on
your provider is easy to compute.

## Toy examples

The 16 development images (one query each) are in `data/toy/`:

```bash
./run_toy.sh                               # default model of the first provider with a key
./run_toy.sh gemini-3.8-flash              # Gemini API
./run_toy.sh google/gemini-3.8-flash       # OpenRouter
./run_toy.sh claude-sonnet-5-5             # Anthropic
./run_toy.sh gpt-5.6-terra                 # OpenAI
ITERATIONS=0 ./run_toy.sh                  # stage 2 only
./run_toy.sh gemini-3.8-flash --topology   # further arguments go to the pipeline
```

Results land in `output/toy/<model>/<image>/` (final mask `rec_mask.png`, log `run.log`).

To check the geometry without any model call:

```bash
python -c "
import numpy as np
from llmseg.geometry import mask_from_splines
th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
ctrl = np.column_stack([100 + 60 * np.cos(th), 100 + 60 * np.sin(th)])
m = mask_from_splines([{'role': 'outer', 'degree': 3, 'control_points': ctrl.tolist()}],
                      [0, 0, 200, 200], (200, 200))
print('coverage %', round(m.mean() * 100, 1))"

python -m pytest              # offline tests: routing, coordinates, exports, API, a full scripted run
```

## Evaluation

The `evals/` harness runs the pipeline on ReasonSeg, RefCOCO/+/g, SA-Co/Gold, LVIS, COCO, ADE20K,
Cityscapes, ODinW13 and RF-100VL and reports each benchmark's metric from the paper. The datasets are
not redistributed; download scripts are in `scripts/` (e.g.
`bash scripts/download_benchmarks.sh reasonseg`), and every run is checkpointed and resumable:

```bash
pip install -e ".[evals]"
bash scripts/download_benchmarks.sh reasonseg
python evals/run_reasonseg.py --split val --model gemini-3.8-flash
MODEL=gemini-3.8-flash bash scripts/reproduce_paper.sh     # every benchmark, paper item selection
```

See [EVALUATION.md](EVALUATION.md) for the downloads of every benchmark, all harness commands and
options, the metrics, the full reproduction protocol and the
[main results](EVALUATION.md#main-results).

## Contributing

Bug reports, bad-mask examples and support for new models are very welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md). The offline test suite needs no key: `python -m pytest`.

## Citation

```bibtex
@misc{hamdi2026llmsegtrainingfreetextpromptedimage,
      title={LLMSeg: Training-Free Text-Prompted Image Segmentation with B-Splines},
      author={Abdullah Hamdi},
      year={2026},
      eprint={2610.29409},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.29409},
}
```

## Acknowledgements

We evaluate on ReasonSeg, RefCOCO/+/g, SA-Co, LVIS, COCO, ADE20K, Cityscapes, ODinW and RF-100VL,
and follow the image evaluation suite of SAM 3. We thank the authors of these benchmarks for making
them available.
