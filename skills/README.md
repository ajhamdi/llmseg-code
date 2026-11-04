# LLMSeg as an agent skill

`skills/llmseg/` packages the LLMSeg method as an [Agent Skill](https://docs.claude.com/en/docs/agents-and-tools/agent-skills/overview):
a `SKILL.md` that teaches a coding agent the detect, trace, refine loop, plus `seg.py`,
a ~190-line rasterizer (numpy + Pillow only). With the skill, **the agent itself is the vision
model**: no API key, SDK or extra model is needed beyond the agent you already run.

The agent writes a `state.json` (boxes, B-spline control points, refinement passes), runs
`seg.py` to render an overlay, looks at it, and appends corrections until the mask is right.

## Install

**Claude Code** (personal skill, available in every project):

```bash
mkdir -p ~/.claude/skills
cp -r skills/llmseg ~/.claude/skills/
```

or per project: `cp -r skills/llmseg .claude/skills/`. Then just ask:
*"segment the dog in photo.jpg and save the mask"*. The skill triggers on any request for a mask,
cutout or outline.

**Other agents** that read `SKILL.md` folders (Codex, Cursor, and others) use the same folder; copy it
into that agent's skills directory.

## Skill or library?

| | `skills/llmseg` | the `llmseg` pipeline |
|---|---|---|
| vision model | the agent you are talking to | any API or local model you pick |
| needs | numpy, Pillow | the provider SDKs |
| best for | one-off masks inside an agent session | scripts, batches, benchmarks, apps |

For an agent that should call the full pipeline (any model, exports, refinement budget) as a tool
instead, use the MCP server: `claude mcp add llmseg -- python -m llmseg.mcp_server` (see the main README).
