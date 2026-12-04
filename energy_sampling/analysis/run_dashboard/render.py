"""Run dashboard: one self-contained HTML page of a battery's runs, from one JSON (format below), live-refreshable.

The page (template.html) is the toy-ladder run-zoo dashboard with every zoo-specific choice moved into the data: a
chart per panel (a problem, a system, a test case), every config's runs drawn on it against a grey baseline, a
metric menu, x-axis switch, knob filters, colour by config or by knob, multi-select (click lines, rows or legend),
hover read-outs, a run-details drawer that marks what differs from the baseline, and a sortable table of end values
with their ratio to the baseline, tinted by which way is better.

    python analysis/run_dashboard/render.py data.json page.html       (from energy_sampling/)

or from Python, render(data, out_path).  render validates first and raises ValueError listing every problem; it never
draws around a malformed file.  Non-finite floats (nan, inf) become null.  A generator writes the JSON; this module
only checks and embeds it.  Generated pages are viewing copies: publish them (artifacts) or open them locally, do not
commit them.  The page is written to a temporary file and moved into place, so a failed render never replaces a good
page.

DATA FORMAT (schema "run_dashboard/1").  Keys marked ? are optional.  Ids are strings.  Numbers are JSON numbers
(true/false are not numbers).  Text fields are plain text, except those marked (md): **bold** is rendered as bold,
nothing else is interpreted.  Bidirectional-override characters are not displayed.

  schema       "run_dashboard/1"
  title        page heading
  note?        (md) the reading guide under the heading: what lines, dots, grey and bands mean; the budget
  guide?       (md) longer reading matter (definitions, sources), folded under the note behind 'how to read this
               page', closed until the viewer opens it.  A blank line starts a new paragraph
  updated?     when the data was exported (shown as is)
  state_key?   localStorage key for the viewer's control state (default: derived from the title)
  nav?         [{label, href, here?: bool}]  sibling pages (levels of a battery); `here` marks this page.  href is
               relative or an http, https or file URL (any other scheme is refused)
  x_axes       [{id, label, fmt?: "count" | "num"}]  the x-axis choices, first = default.  "count" prints 12k / 1.5M
               (steps, calls); "num" prints plain numbers (minutes)
  metrics      [{id, label, short, unit?, menu?, scale: "log" | "linear" | "symlog", better?: "lower" | "higher" | null,
                 floor?: number, ceil?: number, lines?: [{y, label}], ratio?: bool, line_label?, end_only?: bool}]
               first = default.  label = full name (table title); short = axis corner and table header; menu = the
               metric menu's text (default: label + unit).  floor / ceil bound the drawn y range: values beyond are
               drawn at the bound (the tooltip and table show the recorded value).  On a log scale floor defaults to
               1e-3 and both must be > 0; on linear and symlog scales they are unset by default.  lines: horizontal
               reference lines on every panel (a pass mark, a target value), each with a label; the y range always
               includes them (within floor / ceil).  ratio (default: true for log scale, false otherwise; not allowed
               on symlog): table cells show value / baseline value and the geometric mean of those ratios, only where
               both values are > 0; tinting needs ratio and better.  line_label: the dashed line's name in tooltips
               for this metric (default terms.line).  end_only: the metric is recorded once per run (at its end); the
               panel then draws one dot per run, configs side by side, instead of curves
  panels       [{id, name, desc?, lines?: {metric_id: [{y, label}]}}]  one chart each, in this order.  Panel lines are
               drawn in addition to the metric's lines (a per-panel pass mark, a per-panel target)
  baseline?    cid of the reference config (null or absent: no baseline; no ratios, no grey layer)
  knobs?       [{name, label, base, values: [...]}]  the settings configs differ in; base = the baseline's value
               (null: not recorded).  values lists the values to offer as filters (values seen in configs are added
               automatically).  The name 'config' is reserved (the colour-by menu's config entry)
  color_by?    knob name to colour by when the page first opens (default: colour by config)
  configs      [{cid, label, short?, diff: {knob_name: value}, color?: 1..10, t0?: number | null}]  label = what this
               config changes, in words; short = legend text (default: the label's most distinctive '; '-separated
               part, + the count of the rest).  color: fixed series colour index; default: position among non-baseline
               configs, cycling over the indices no config claims explicitly.  A config keeps its colour when others
               are filtered out; selecting it only thickens it.  t0: when the config's first run started (epoch
               seconds; null or absent = not started yet).  The legend, the table's default order and the end_only
               panels list configs oldest first by t0, not-started last, ties in the order of this list; with no t0
               anywhere, in the order of this list (never alphabetical)
  details?     {cid: [{title, compare?: bool, lines: [{label, items: [[key, text], ...]}]}]}  the run-details drawer:
               every selected config (latest first) then the baseline, one card each.  On a non-baseline card an item
               whose (section title, line label, key) has a different text in the baseline's card, or which the
               baseline's card lacks, is highlighted; compare: false exempts a section (default true)
  phases?      [{name}]  required if runs' points carry a phase array (indices into it): phase 0 points are joined by
               a dotted line, later phases by solid lines (e.g. MLE then TB)
  terms?       {points: "evaluations", line: "training loss"}  names of the two series kinds in the controls
  tooltip?     [{key, label, unit?, key2?, flag?: bool}]  extra read-outs at a hovered point: run.points[key][i] for
               the hovered index i (key2: printed as 'value–value2', a range; flag: show the label only when the
               value is true)
  pass?        {label, rule, x?: x_axis_id}  adds a table column: per config, the panels whose judged runs all pass
               at the end, of the panels judged, and the latest x by which they first passed.  rule (md) goes in the
               table caption
  table_note?  (md) extra table caption text (definitions the table needs)

  runs         [{name, cid, panel, seed?, status, error?,
                 points?: {x_id: [...], metric_id: [...], phase?: [...], <tooltip key>: [...]},
                 line?: {x_id: [...], metric_id: [...]},
                 end?: {metric_id: value}, extent?: {x_id: value}, bands?: [{x, from, to, label?}],
                 marks?: [{x, at, label?}], pass_end?: bool | null, pass_at?: number | null}]
    status     "done" | "running" | "queued" | "failed"
    points     sparse evaluations (dots joined by a line).  Every array has one entry per point; an x array may be
               absent (the points are then not drawn on that axis).  x and metric values are numbers or null.  A null
               value (or a value <= 0 on a log metric) is skipped: no dot, and the line joins the finite neighbours,
               so a metric recorded at only some points (once per round, or once at the end) still reads as one series
    line       a dense trace (training loss, a running estimate).  Drawn faint and dashed when the run also has
               points for the chosen metric, solid when it is the metric's only source.  A null value is a gap
    end        the run's end value per metric for the table (done runs).  Absent (or null, or <= 0 on a log metric):
               the last acceptable point value, else the last acceptable line value.  A table cell with an unfinished
               run reads every run of the cell at the unfinished runs' latest x (@x, on the first x axis they record)
               and compares with the baseline at that x
    extent     the run's planned x-range per axis (sets the axis end before the run reaches it)
    bands      shaded x-spans (an LR decay window); drawn from the last selected config's run on the panel, else
               the baseline's
    marks      vertical rules (a phase hand-off); drawn from the baseline's run on the panel, else any run's
    pass_end   whether the run passes the `pass` rule at its end (null: cannot be judged)
    pass_at    the first x (on axis pass.x, default the first axis) at which it passed

Every cid a run names must be in configs; every panel id in panels; every metric id or x id used as a key in points,
line, end, extent must be declared (other keys in points are allowed only if a tooltip entry names them, or they are
'phase').  Arrays within one points or line block must have equal lengths.  A run may carry no other keys.
"""
import argparse
import json
import math
import os
import re
import sys
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "template.html")
SCHEMA = "run_dashboard/1"
STATUSES = ("done", "running", "queued", "failed")
SCALES = ("log", "linear", "symlog")
RUN_KEYS = {"name", "cid", "panel", "seed", "status", "error", "points", "line", "end", "extent", "bands", "marks",
            "pass_end", "pass_at"}
HREF_SCHEMES = ("", "http", "https", "file")


def clean(o):
    """Copy of o with non-finite floats as None (JSON has no nan/inf; the page reads null as a gap)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if o is None or isinstance(o, (str, bool, int)):
        return o
    if hasattr(o, "item"):  # numpy / torch scalars
        return clean(o.item())
    if hasattr(o, "tolist"):  # numpy arrays
        return clean(o.tolist())
    raise TypeError(f"not JSON data: {type(o).__name__}")


def num(v):
    """A JSON number (bool is not one)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def href_ok(h):
    """Relative, or an http / https / file URL.  Control characters and spaces are removed first, as a browser does
    before it reads the scheme."""
    s = re.sub(r"[\x00-\x20\x7f]", "", h)
    try:
        return urlsplit(s).scheme.lower() in HREF_SCHEMES
    except ValueError:
        return False


def validate(d):
    """Problems in d as a list of strings (empty = valid).  Never raises on malformed input."""
    err = []

    def tname(typ):
        return typ.__name__ if isinstance(typ, type) else " or ".join(t.__name__ for t in typ)

    def need(obj, key, typ, where):
        if not isinstance(obj, dict) or key not in obj:
            err.append(f"{where}: missing '{key}'")
            return None
        v = obj[key]
        if typ is not None and (not isinstance(v, typ) or (isinstance(v, bool) and bool not in (typ if isinstance(typ, tuple) else (typ,)))):
            err.append(f"{where}.{key}: expected {tname(typ)}, got {type(v).__name__}")
            return None
        return v

    def opt(obj, key, typ, where, default=None):
        """obj[key] if present and of type typ (None allowed); a problem otherwise."""
        if not isinstance(obj, dict) or obj.get(key) is None:
            return default
        v = obj[key]
        if not isinstance(v, typ) or (isinstance(v, bool) and bool not in (typ if isinstance(typ, tuple) else (typ,))):
            err.append(f"{where}.{key}: expected {tname(typ)}, got {type(v).__name__}")
            return default
        return v

    def lst(v, where):
        if v is None:
            return []
        if not isinstance(v, list):
            err.append(f"{where}: expected a list, got {type(v).__name__}")
            return []
        return v

    def dct(v, where):
        if v is None:
            return {}
        if not isinstance(v, dict):
            err.append(f"{where}: expected an object, got {type(v).__name__}")
            return {}
        return v

    def ref_lines(v, where):
        for j, ln in enumerate(lst(v, where)):
            if not isinstance(ln, dict) or not num(ln.get("y")):
                err.append(f"{where}[{j}]: needs a numeric y")
            elif not isinstance(ln.get("label"), str) or not ln["label"]:
                err.append(f"{where}[{j}]: needs a label (what the line marks)")

    if not isinstance(d, dict):
        return ["top level: expected an object"]
    if d.get("schema") != SCHEMA:
        err.append(f"schema: expected '{SCHEMA}', got {d.get('schema')!r}")
    need(d, "title", str, "top")
    for k in ("note", "guide", "updated", "state_key", "table_note"):
        opt(d, k, str, "top")
    xs = need(d, "x_axes", list, "top") or []
    ms = need(d, "metrics", list, "top") or []
    ps = need(d, "panels", list, "top") or []
    cs = need(d, "configs", list, "top") or []
    rs = need(d, "runs", list, "top") or []
    if not xs:
        err.append("x_axes: at least one axis")
    if not ms:
        err.append("metrics: at least one metric")

    def ids(items, key, where):
        out = []
        for i, it in enumerate(items):
            v = need(it, key, str, f"{where}[{i}]")
            if v is not None:
                if v in out:
                    err.append(f"{where}[{i}]: duplicate {key} '{v}'")
                out.append(v)
        return out

    x_ids = ids(xs, "id", "x_axes")
    for i, x in enumerate(xs):
        need(x, "label", str, f"x_axes[{i}]")
        if isinstance(x, dict) and x.get("fmt", "count") not in ("count", "num"):
            err.append(f"x_axes[{i}].fmt: 'count' or 'num'")
    m_ids = ids(ms, "id", "metrics")
    metric = {}
    for i, m in enumerate(ms):
        w = f"metrics[{i}]"
        need(m, "label", str, w)
        need(m, "short", str, w)
        if not isinstance(m, dict):
            continue
        metric[m.get("id")] = m
        for k in ("unit", "menu", "line_label"):
            opt(m, k, str, w)
        for k in ("ratio", "end_only"):
            opt(m, k, bool, w)
        sc = m.get("scale")
        if sc not in SCALES:
            err.append(f"{w}.scale: one of {SCALES}")
        if m.get("better") not in (None, "lower", "higher"):
            err.append(f"{w}.better: 'lower', 'higher' or null")
        fl, ce = opt(m, "floor", (int, float), w), opt(m, "ceil", (int, float), w)
        if sc == "log" and ((fl is not None and fl <= 0) or (ce is not None and ce <= 0)):
            err.append(f"{w}: floor and ceil must be > 0 on a log scale")
        if ce is not None and not (fl if fl is not None else (1e-3 if sc == "log" else -math.inf)) < ce:
            err.append(f"{w}: floor must be below ceil (log scale: floor defaults to 1e-3)")
        if sc == "symlog" and m.get("ratio") is True:
            err.append(f"{w}.ratio: not allowed on a symlog metric (signed values have no ratio)")
        ref_lines(m.get("lines"), f"{w}.lines")
    clash = set(x_ids) & set(m_ids)
    if clash:
        err.append(f"x_axes and metrics share ids {sorted(clash)}")
    p_ids = ids(ps, "id", "panels")
    for i, p in enumerate(ps):
        need(p, "name", str, f"panels[{i}]")
        if not isinstance(p, dict):
            continue
        opt(p, "desc", str, f"panels[{i}]")
        for k, lns in dct(p.get("lines"), f"panels[{i}].lines").items():
            if k not in m_ids:
                err.append(f"panels[{i}].lines: unknown metric '{k}'")
            ref_lines(lns, f"panels[{i}].lines.{k}")
    c_ids = ids(cs, "cid", "configs")
    for i, c in enumerate(cs):
        need(c, "label", str, f"configs[{i}]")
        need(c, "diff", dict, f"configs[{i}]")
        opt(c, "short", str, f"configs[{i}]")
        opt(c, "t0", (int, float), f"configs[{i}]")
        col = c.get("color") if isinstance(c, dict) else None
        if col is not None and not (isinstance(col, int) and not isinstance(col, bool) and 1 <= col <= 10):
            err.append(f"configs[{i}].color: an integer 1..10")
    kn = lst(d.get("knobs"), "knobs")
    k_names = ids(kn, "name", "knobs")
    for i, k in enumerate(kn):
        if isinstance(k, dict):
            if "base" not in k:
                err.append(f"knobs[{i}]: missing 'base'")
            lst(k.get("values"), f"knobs[{i}].values")
            if k.get("name") == "config":
                err.append(f"knobs[{i}]: the name 'config' is reserved (the colour-by menu's config entry)")
    for i, c in enumerate(cs):
        for k in (c.get("diff") or {}) if isinstance(c, dict) and isinstance(c.get("diff"), dict) else {}:
            if k not in k_names:
                err.append(f"configs[{i}] ({c.get('cid')}): diff key '{k}' is not a knob")
    cb = d.get("color_by")
    if cb is not None and cb not in k_names:
        err.append(f"color_by '{cb}' is not a knob")
    b = d.get("baseline")
    if b is not None and b not in c_ids:
        err.append(f"baseline '{b}' is not a config")
    tips = lst(d.get("tooltip"), "tooltip")
    tip_keys = set()
    for i, t in enumerate(tips):
        k = need(t, "key", str, f"tooltip[{i}]")
        lb = need(t, "label", str, f"tooltip[{i}]")
        if lb == "":
            err.append(f"tooltip[{i}].label: empty")
        if k is not None:
            tip_keys.add(k)
        k2 = opt(t, "key2", str, f"tooltip[{i}]")
        if k2 is not None:
            tip_keys.add(k2)
        opt(t, "unit", str, f"tooltip[{i}]")
        opt(t, "flag", bool, f"tooltip[{i}]")
    tm = dct(d.get("terms"), "terms")
    for k in ("points", "line"):
        opt(tm, k, str, "terms")
    phases = lst(d.get("phases"), "phases")
    for i, ph in enumerate(phases):
        need(ph, "name", str, f"phases[{i}]")
    ps_ = d.get("pass")
    if ps_ is not None:
        if not isinstance(ps_, dict) or not isinstance(ps_.get("label"), str):
            err.append("pass: needs a label")
        else:
            opt(ps_, "rule", str, "pass")
            if ps_.get("x") is not None and ps_["x"] not in x_ids:
                err.append(f"pass.x '{ps_['x']}' is not an x axis")
    for cid, secs in dct(d.get("details"), "details").items():
        if cid not in c_ids:
            err.append(f"details: unknown config '{cid}'")
        for j, s in enumerate(lst(secs, f"details.{cid}")):
            w = f"details.{cid}[{j}]"
            need(s, "title", str, w)
            opt(s, "compare", bool, w)
            for li, ln in enumerate(lst(s.get("lines") if isinstance(s, dict) else None, f"{w}.lines")):
                need(ln, "label", str, f"{w}.lines[{li}]")
                for ii, it in enumerate(lst(ln.get("items") if isinstance(ln, dict) else None, f"{w}.lines[{li}].items")):
                    if not (isinstance(it, list) and len(it) == 2 and all(isinstance(q, str) for q in it)):
                        err.append(f"{w}.lines[{li}].items[{ii}]: expected [key, text] (two strings)")
    for i, nv in enumerate(lst(d.get("nav"), "nav")):
        need(nv, "label", str, f"nav[{i}]")
        h = need(nv, "href", str, f"nav[{i}]")
        if h is not None and not href_ok(h):
            err.append(f"nav[{i}].href: only relative, http, https or file links ({h!r})")
        opt(nv, "here", bool, f"nav[{i}]")

    names = set()
    for i, r in enumerate(rs):
        w = f"runs[{i}]"
        nm = need(r, "name", str, w)
        if nm is not None:
            w = f"runs[{i}] ({nm})"
            if nm in names:
                err.append(f"{w}: duplicate run name")
            names.add(nm)
        if not isinstance(r, dict):
            continue
        extra_keys = sorted(set(r) - RUN_KEYS)
        if extra_keys:
            err.append(f"{w}: unknown keys {extra_keys}")
        cid = need(r, "cid", str, w)
        if cid is not None and cid not in c_ids:
            err.append(f"{w}: cid '{cid}' is not a config")
        pn = need(r, "panel", str, w)
        if pn is not None and pn not in p_ids:
            err.append(f"{w}: panel '{pn}' is not a panel")
        if r.get("status") not in STATUSES:
            err.append(f"{w}: status must be one of {STATUSES}")
        opt(r, "error", str, w)
        for blk, extra in (("points", tip_keys | {"phase"}), ("line", set())):
            B = r.get(blk)
            if B is None:
                continue
            if not isinstance(B, dict):
                err.append(f"{w}.{blk}: expected an object")
                continue
            lens = set()
            for k, v in B.items():
                if k not in x_ids and k not in m_ids and k not in extra:
                    err.append(f"{w}.{blk}: unknown key '{k}' (not an x axis, metric{', tooltip key or phase' if extra else ''})")
                if not isinstance(v, list):
                    err.append(f"{w}.{blk}.{k}: expected a list")
                    continue
                lens.add(len(v))
                if k in x_ids or k in m_ids:
                    bad = next((q for q in v if q is not None and not num(q)), None)
                    if bad is not None:
                        err.append(f"{w}.{blk}.{k}: values must be numbers or null (found {bad!r})")
                elif k == "phase":
                    if not phases:
                        err.append(f"{w}.points.phase: phase indices need a top-level 'phases' list")
                    elif any(q is not None and not (isinstance(q, int) and not isinstance(q, bool) and 0 <= q < len(phases)) for q in v):
                        err.append(f"{w}.points.phase: values must be indices into phases (0..{len(phases) - 1}) or null")
            if len(lens) > 1:
                err.append(f"{w}.{blk}: arrays of different lengths {sorted(lens)}")
        for blk, keys in (("end", m_ids), ("extent", x_ids)):
            for k, v in dct(r.get(blk), f"{w}.{blk}").items():
                if k not in keys:
                    err.append(f"{w}.{blk}: unknown key '{k}'")
                if v is not None and not num(v):
                    err.append(f"{w}.{blk}.{k}: expected a number or null, got {type(v).__name__}")
        for blk, fields in (("bands", ("from", "to")), ("marks", ("at",))):
            for j, it in enumerate(lst(r.get(blk), f"{w}.{blk}")):
                if not isinstance(it, dict) or it.get("x") not in x_ids:
                    err.append(f"{w}.{blk}[{j}]: x must be an x axis id")
                    continue
                for f in fields:
                    if it.get(f) is not None and not num(it[f]):
                        err.append(f"{w}.{blk}[{j}].{f}: expected a number")
                opt(it, "label", str, f"{w}.{blk}[{j}]")
        if r.get("pass_end") is not None and not isinstance(r["pass_end"], bool):
            err.append(f"{w}.pass_end: true, false or null")
        if r.get("pass_at") is not None and not num(r["pass_at"]):
            err.append(f"{w}.pass_at: a number or null, got {type(r['pass_at']).__name__}")
    if b is not None and rs and not any(isinstance(r, dict) and r.get("cid") == b for r in rs):
        err.append(f"baseline '{b}' has no runs")
    return err


def payload_of(d):
    """d as JSON safe inside <script type="application/json">: '<', '>' and '&' are written as \\u escapes (valid
    JSON, they only occur inside strings), so no text can end the data element or switch the HTML tokenizer into a
    script-escape state ('<!--' followed by '<script')."""
    s = json.dumps(d, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render(data, out):
    """Validate data, embed it in the template, write out (HTML) atomically.  Returns out."""
    d = clean(data)
    problems = validate(d)
    if problems:
        raise ValueError("run_dashboard data invalid:\n  " + "\n  ".join(problems))
    with open(TEMPLATE, encoding="utf-8") as fh:
        tpl = fh.read()
    if tpl.count("__DATA__") != 1:
        raise RuntimeError(f"{TEMPLATE} must contain __DATA__ exactly once")
    page = tpl.replace("__DATA__", payload_of(d)).encode("utf-8")   # encoding errors raise here, before any write
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(page)
    os.replace(tmp, out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", help="dashboard JSON (schema run_dashboard/1)")
    ap.add_argument("out", help="HTML page to write")
    ap.add_argument("--check", action="store_true", help="validate only")
    a = ap.parse_args()
    with open(a.data, encoding="utf-8") as fh:
        data = json.load(fh)
    if a.check:
        problems = validate(clean(data))
        print("\n".join(problems) if problems else "valid")
        sys.exit(1 if problems else 0)
    render(data, a.out)
    n = len(data.get("runs", []))
    print(f"{a.out}: {n} runs, {os.path.getsize(a.out) // 1024} kB")


if __name__ == "__main__":
    main()
