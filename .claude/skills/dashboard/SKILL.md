---
name: dashboard
description: Build or refresh an interactive run dashboard for a battery of runs (the toy-ladder zoo page's format, generalized), with one chart per panel against a grey baseline, a metric menu, an x zoom (drag or typed range), a y range (typed for every panel, shift-drag for one), knob filters, multi-select, a run-details drawer and a sortable table of end values, then check it and publish it as a private page. Use when the user invokes /dashboard, optionally with a battery or run directory, or asks to "make a dashboard / zoo page for these runs" or to "refresh the dashboard". Not for training-protocol cards (/protocol) or code-workflow diagrams (/workvis).
---

# dashboard — one page per battery, in the zoo format

The tool lives in `energy_sampling/analysis/run_dashboard/`. The data format is the docstring of `render.py` (schema `run_dashboard/1`), and that docstring is the contract. `template.html` is the page; `check_page.py` is the headless check; `test_render.py` holds the fast tests. A battery gets a page by having an **exporter** that writes the JSON. The repository has two exporters:

- `analysis/nsde_toys/dashboard_data.py`: the neural-SDE half-bridge toys, all waves (`--page` also renders the page).
- `analysis/run_dashboard/from_zoo.py`: converts a toy-ladder zoo export (`analysis/toy_ladder/zoo_data.py`) into the format.

## Steps

1. **Exporter.** Reuse the battery's existing exporter, or write one beside the battery code (`analysis/<battery>/dashboard_data.py`), read-only on the run files. Settle these choices, and put each one in the data, not in the template:
   - **Panels.** A panel is a problem, system or start.
   - **Baseline.** A config whose effective arguments match exactly, pooled across seeds.
   - **Configs.** One per arm. The `diff` holds only knobs; `label` gives the diff in words. Set `t0` (the first run's start, epoch seconds; null until it starts) so the page lists configs oldest first; without it the page keeps the order of the `configs` list, so write that list in launch order.
   - **Metrics.** Each has a label and unit. Set `scale`, plus `better` only where one direction is right. Set `floor`/`ceil` so a failed run cannot stretch the axis. Use `end_only` for a value recorded once per run.
   - **Pass rule**, if the battery has one.
   - **Note and guide.** `note` is the short reading guide. Definitions and data sources go in `guide`, which the page folds away.
   - **Panel call-outs** (optional). `panels[].info` gives a panel an 'about' button: `text` is its motivation (cite the spec or record it comes from; invent none), and `figures` (at most 3) are data, never markup: `curves` (PES or profile along a coordinate) or `heatmap` (a 2-D landscape; set `equal_scale: true` when a direction in the plane matters, so its angle reads true; give a segment `side: "left"` or `"right"` when its label names one side, e.g. a dividing line's 'B: s > ...'), keys in `render.py`'s docstring.

   End values come from the final evaluation. Mark a failed run `failed` and keep its logged points.
2. **Validate and render.** Run `python analysis/run_dashboard/render.py data.json page.html` from `energy_sampling/`. It refuses a malformed file and lists every problem. Data and pages go under `SCRATCH/<battery>/dashboard/`, never `D:` and never a commit.
3. **Headless check.** Run `CUDA_VISIBLE_DEVICES=-1 C:/Users/mikem/venvs/csd_mxt_gfn/Scripts/python.exe analysis/run_dashboard/check_page.py page.html --out <dir>`. That venv has Playwright; the system Python does not. Success criterion: `RESULT PASS`. That means the page drew its own data, with no page or console errors, overflow, chart-text overlap or failed control. Then read the screenshots yourself.
4. **Numbers.** check_page does not judge values. Recompute at least three table cells (baseline, one arm, one other panel) directly from the raw run files, not from the exporter's JSON. Compare them with the rendered table: read it with Playwright, `table tbody tr`.
5. **Publish.** Publish `page.html` as `index.html` of a private artifact with `publish_files`, then give the link. On a refresh, republish to the same slug, using `base_version` from `get_artifact`.

## Rules

- Format changes go in `render.py` (docstring + `validate`), `template.html` and `test_render.py` together. Run `python -m pytest -q analysis/run_dashboard/test_render.py` (fast tier, no torch). Then re-run check_page on both a zoo page and the neural-SDE page.
- Do not edit the toy-ladder session's own files (`analysis/toy_ladder/`, its scratchpad page). `from_zoo.py` only reads their export.
- In shell heredocs on this machine, `\n` inside a quoted string becomes a real newline. Make edits containing escape sequences with the Edit tool.
