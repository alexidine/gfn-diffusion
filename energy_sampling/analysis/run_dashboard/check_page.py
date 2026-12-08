"""Headless check of a rendered run dashboard page (render.py output).

    python analysis/run_dashboard/check_page.py page.html [--out shots_dir]

Opens the page in Chromium (playwright) at desk 1400x1000 and phone 390x844, light and dark: checks that the page
rendered its own embedded data (the data element parses, exactly 2 script elements, the heading is the data's title,
one chart per panel, each chart svg holding marks and no panel-header icon holding any, table rows when there are
runs), records page errors and console errors/warnings, flags elements that stick out past the right edge of the
viewport (outside a scrolling container), and saves two screenshots per view (top, charts).  In every view it opens
each panel's call-out (panels[].info; the number of 'about' buttons must equal the number of panels with info): focus
moves into it, every figure drew (an svg with paths or rects; a legend entry per series from 2 series), the call-out
fits the viewport (a full-width bottom sheet on the phone; beside its panel on the desk) with nothing sticking out
sideways, no two svg texts of a figure overprint by more than 2 px and none is cut by its svg's edge, each figure shows
a read-out under the pointer, and Esc closes it with focus back on its button (a screenshot per call-out).  Then, at
desk light, drives every control: each metric on each x axis (checking that no two svg texts
of a panel overprint), colour by each knob, each status chip, one 'only' chip and one knob-filter chip, the
points/line toggles, every table header (sort), selection via the legend and via a table row, the x zoom (a drag on the
first panel, double-click reset, a typed range, the full button), the y zoom (a typed range marks every panel, the
auto button, a shift-drag sets the first panel's own window, double-click reset), a hover over each panel, Esc, the drawer toggle and
Reset, and checks the visible effect of the selection, hover, Esc and Reset; with call-outs present, also that Esc
closes one without clearing the selection, a click outside and the close button close it, Enter opens it and an arrow
key moves a focused figure's read-out, and opening a second panel's replaces the first.  On first open the
legend and the table rows must follow the default config order (oldest first by config.t0, ties and no t0 in the
data's order), and Reset must restore that order after the header sorts.  Every action
runs inside a labelled step, so a failure is a reported problem, not a traceback.  Prints a labelled report; exit code 1
on any problem.  Screenshots go to --out (default: <page>_shots next to the page).

Not covered: whether the numbers shown are the right ones (compare cells with the data by hand or with a parity
script), and overlap between texts outside the charts.
"""
import argparse
import math
import pathlib
import sys

from playwright.sync_api import sync_playwright

VIEWS = [('desk_light', 1400, 1000, 'light'), ('desk_dark', 1400, 1000, 'dark'),
         ('phone_light', 390, 844, 'light'), ('phone_dark', 390, 844, 'dark')]

# what the page shows against what its embedded data says it should show
RENDERED = """() => {
  const out = {}, el = document.getElementById('data');
  try { out.data = JSON.parse(el ? el.textContent : 'null'); } catch (e) { out.data = null; out.parse = String(e); }
  out.scripts = document.scripts.length;
  out.h1 = document.getElementById('h1') ? document.getElementById('h1').textContent : null;
  out.panels = document.querySelectorAll('#charts .panel').length;
  out.rows = document.querySelectorAll('#tbl tbody tr[data-cid]').length;
  // a chart svg with no content (axes are always drawn): the panel drew somewhere else or not at all
  out.blank = [...document.querySelectorAll('#charts .panel')].map((f, i) => { const s = f.querySelector('.fig>svg'); return !s || !s.childElementCount ? i + 1 : 0; }).filter(Boolean);
  out.glyph = [...document.querySelectorAll('#charts .panel figcaption svg')].filter(s => s.querySelector('text, rect, line')).length;
  return out;
}"""

# pairs of svg texts in one panel whose boxes overlap by more than 6 px in both directions
OVERLAP = """() => {
  const out = [];
  document.querySelectorAll('#charts .panel').forEach((f, pi) => {
    const ts = [...f.querySelectorAll('svg text')].filter(t => t.textContent.trim()).map(t => [t.textContent.trim(), t.getBoundingClientRect()]);
    for (let i = 0; i < ts.length; i++) for (let j = i + 1; j < ts.length; j++) {
      const a = ts[i][1], b = ts[j][1], ox = Math.min(a.right, b.right) - Math.max(a.left, b.left), oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (ox > 6 && oy > 6) out.push('panel ' + (pi + 1) + ': "' + ts[i][0].slice(0, 30) + '" over "' + ts[j][0].slice(0, 30) + '" (' + Math.round(ox) + 'x' + Math.round(oy) + ' px)');
    }
  });
  return out;
}"""

BIDI = dict.fromkeys(map(ord, '\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069'))

# config order as the page shows it: legend entries (colour by config), table rows below the baseline, the caption's
# words for the row order
ORDER = """() => ({
  legend: [...document.querySelectorAll('#legend button[data-cid]:not(.base)')].map(e => e.dataset.cid),
  rows: [...document.querySelectorAll('#tbl tbody tr[data-cid]:not(.isbase)')].map(e => e.dataset.cid),
  words: (document.getElementById('tsort') || {}).textContent || ''
})"""


def default_order(d):
    """Non-baseline config ids in the format's default order: t0 ascending (not a finite number = not started, last),
    ties in the configs' list order."""
    def t0(c):
        v = c.get('t0')
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else math.inf
    cs = [(i, c) for i, c in enumerate(d.get('configs') or []) if isinstance(c, dict) and c.get('cid') is not None
          and c.get('cid') != d.get('baseline')]
    return [str(c['cid']) for i, c in sorted(cs, key=lambda ic: (t0(ic[1]), ic[0]))]


def order_problems(seq, want, where):
    """seq (cids shown) must follow want (default order) restricted to the configs shown."""
    unknown = [c for c in seq if c not in want]
    if unknown:
        return [f'{where}: configs not in the data {unknown[:5]}']
    exp = [c for c in want if c in set(seq)]
    if seq != exp:
        k = next((i for i, (a, b) in enumerate(zip(seq, exp)) if a != b), None)
        if k is None:
            return [f'{where}: {len(seq)} entries for {len(exp)} configs (a config shown twice?)']
        return [f'{where}: not in the default order (oldest first by t0, ties in data order); position {k + 1} shows '
                f'{seq[k]!r}, expected {exp[k]!r}']
    return []


def rendered_problems(pg):
    """The page drew its own data: parseable data element, 2 scripts, heading = title, a chart per panel, table rows."""
    r, out = pg.evaluate(RENDERED), []
    d = r.get('data')
    if not isinstance(d, dict):
        return [f"data element does not parse as an object ({r.get('parse', 'null')}): the page shows nothing of the data"]
    if r['scripts'] != 2:
        out.append(f"{r['scripts']} script elements, expected 2 (data + app): the data text may have swallowed the app script")
    want = str(d.get('title') or 'Run dashboard').translate(BIDI)
    if r['h1'] != want:
        out.append(f"heading {r['h1']!r}, expected the data's title {want!r}")
    if r['panels'] != len(d.get('panels') or []) and (d.get('runs') or []):
        out.append(f"{r['panels']} charts, expected {len(d.get('panels') or [])} (one per panel)")
    if (d.get('runs') or []) and not r['rows']:
        out.append('the table has no config rows although the data has runs')
    if (d.get('runs') or []) and r['blank']:
        out.append(f"panels {r['blank'][:8]}: the chart svg is empty (the panel drew nothing, or drew outside its chart)")
    if r['glyph']:
        out.append(f"{r['glyph']} panel-header icons hold chart marks (a chart drew into a header svg)")
    return out


# panel call-outs (panels[].info): what the data asks for, per panel with info: [panel index, name, figures [kind, series]]
INFO_WANT = """() => {
  const d = JSON.parse(document.getElementById('data').textContent) || {};
  return (d.panels || []).map((p, i) => [i, p.name, p.info]).filter(q => q[2] && typeof q[2] === 'object')
    .map(([i, n, f]) => [i, n, (f.figures || []).slice(0, 3).map(g => [g.kind, (g.series || []).length])]);
}"""

# the open call-out: placement, focus, figures drawn, overflow, svg texts overprinting or cut by their svg
POPUP = """(i) => {
  const el = document.getElementById('infoPop'), btn = document.querySelectorAll('#charts .panel button.about')[i];
  if (!el || el.hidden) return { open: false, focusOnButton: !!btn && document.activeElement === btn };
  const r = el.getBoundingClientRect(), W = document.documentElement.clientWidth, H = window.innerHeight;
  const cr = r.left + el.clientLeft + el.clientWidth;   // right edge of the popup's content box
  const out = { open: true, heading: (el.querySelector('h2') || {}).textContent || '', focusIn: el.contains(document.activeElement),
    expanded: btn ? btn.getAttribute('aria-expanded') : null, label: btn ? btn.getAttribute('aria-label') : null,
    rect: [r.left, r.top, r.right, r.bottom].map(Math.round), W, H, hscroll: el.scrollWidth > el.clientWidth + 1,
    figs: [], wide: [], overlap: [], outside: [] };
  const pr = btn ? btn.closest('.panel').getBoundingClientRect() : null;   // by its panel: over it or beside it (24 px)
  out.near = !pr || (r.left < pr.right + 24 && r.right > pr.left - 24 && r.top <= pr.bottom + 1 && r.bottom >= pr.top - 1);
  out.coversButton = !!btn && (() => { const b = btn.getBoundingClientRect(); return r.left < b.right && r.right > b.left && r.top < b.bottom && r.bottom > b.top; })();
  if (r.left < -1 || r.right > W + 1 || r.top < -1 || r.bottom > H + 1) out.wide.push('popup [' + out.rect + '] outside the ' + W + 'x' + H + ' viewport');
  for (const e of el.querySelectorAll('*')) {
    if (e.closest('svg') && e.tagName.toLowerCase() !== 'svg') continue;
    const q = e.getBoundingClientRect();
    if (q.width && q.right > cr + 1) out.wide.push(e.tagName.toLowerCase() + '.' + (e.getAttribute('class') || '') + ' right=' + Math.round(q.right) + ' > ' + Math.round(cr));
  }
  el.querySelectorAll('.ifig').forEach((fg, k) => {
    const s = fg.querySelector('svg'), sr = s.getBoundingClientRect();
    const drawn = [...s.querySelectorAll('path, rect')].some(p => (p.getAttribute('d') || +p.getAttribute('width') > 0) && getComputedStyle(p).display !== 'none');
    const ts = [...s.querySelectorAll('text')].filter(t => t.textContent.trim()).map(t => [t.textContent.trim(), t.getBoundingClientRect()]);
    for (const [s0, a] of ts) if (a.left < sr.left - 1 || a.right > sr.right + 1 || a.top < sr.top - 1 || a.bottom > sr.bottom + 1) out.outside.push('figure ' + (k + 1) + ': "' + s0.slice(0, 30) + '" cut by its svg edge');
    for (let a = 0; a < ts.length; a++) for (let b = a + 1; b < ts.length; b++) {
      const A = ts[a][1], B = ts[b][1], ox = Math.min(A.right, B.right) - Math.max(A.left, B.left), oy = Math.min(A.bottom, B.bottom) - Math.max(A.top, B.top);
      if (ox > 2 && oy > 2) out.overlap.push('figure ' + (k + 1) + ': "' + ts[a][0].slice(0, 30) + '" over "' + ts[b][0].slice(0, 30) + '" (' + Math.round(ox) + 'x' + Math.round(oy) + ' px)');
    }
    out.figs.push({ drawn, texts: ts.length, legend: fg.querySelectorAll('.ileg span').length, w: Math.round(sr.width), h: Math.round(sr.height) });
  });
  return out;
}"""

# a figure's read-out after the pointer moved to its svg's centre
FIG_TIP = """(k) => { const t = document.querySelectorAll('#infoPop .ifig .ftip')[k]; return !!t && !t.hidden && t.textContent.trim().length > 0; }"""


def popup_problems(st, want, where, sheet):
    """Problems in an open call-out's state st (POPUP) against the data's figures want ([kind, n series] each)."""
    out = []
    if not st.get('open'):
        return [f'{where}: the call-out did not open']
    if not st['focusIn']:
        out.append(f'{where}: focus did not move into the call-out')
    if st['expanded'] != 'true':
        out.append(f"{where}: the button's aria-expanded is {st['expanded']!r}, not 'true'")
    if len(st['figs']) != len(want):
        out.append(f"{where}: {len(st['figs'])} figures drawn, the data has {len(want)}")
    for k, (fg, (kind, ns)) in enumerate(zip(st['figs'], want)):
        if not fg['drawn']:
            out.append(f'{where}: figure {k + 1} ({kind}) drew no path or rect')
        if kind == 'curves' and ns >= 2 and fg['legend'] != ns:
            out.append(f"{where}: figure {k + 1} has {fg['legend']} legend entries for {ns} series")
    if st['hscroll']:
        out.append(f'{where}: the call-out scrolls sideways')
    if not sheet and not st['near']:
        out.append(f"{where}: the popover [{st['rect']}] is not by its panel")
    if st['W'] >= 1300 and st['coversButton']:   # two columns: room beside the panel, so its button stays clickable
        out.append(f"{where}: the popover [{st['rect']}] covers its own about button")
    if sheet:
        l, t, r, b = st['rect']
        if l > 1 or r < st['W'] - 1 or b < st['H'] - 1:
            out.append(f"{where}: not a full-width bottom sheet ({st['rect']} in {st['W']}x{st['H']})")
    out += [f'{where}: overflow {o}' for o in st['wide'][:5]]
    out += [f'{where}: {o}' for o in st['outside'][:5]]
    out += [f'{where}: text overlap, {o}' for o in st['overlap'][:5]]
    return out


def callout_checks(pg, where, shots=None):
    """Open every panel's call-out in turn: it opens with focus inside, draws its figures, fits the view, no figure text
    overprints another or is cut, each figure answers a hover, Esc closes it and returns focus to its button.  The
    number of 'about' buttons must equal the number of panels with info.  Returns (problems, n opened)."""
    want, out = pg.evaluate(INFO_WANT), []
    btns = pg.query_selector_all('#charts .panel button.about')
    if len(btns) != len(want):
        return [f'{where}: {len(btns)} about buttons for {len(want)} panels with info'], 0
    sheet = pg.viewport_size['width'] < 600
    for i, (pi, name, figs) in enumerate(want):
        w = f'{where}, call-out {i + 1} ({str(name)[:30]})'
        try:
            btns[i].click()
            pg.wait_for_timeout(150)
            st = pg.evaluate(POPUP, i)
            out += popup_problems(st, figs, w, sheet)
            if st.get('open') and st['label'] != 'About ' + str(name).translate(BIDI):
                out.append(f"{w}: button aria-label {st['label']!r}")
            if shots is not None:
                pg.screenshot(path=str(shots / f'{where}_about{i + 1}.png'))
            for k in range(len(st.get('figs', []))):
                s = pg.query_selector_all('#infoPop .ifig svg')[k]
                s.scroll_into_view_if_needed()
                bb = s.bounding_box()
                pg.mouse.move(bb['x'] + bb['width'] * 0.5, bb['y'] + bb['height'] * 0.5)
                pg.wait_for_timeout(60)
                if not pg.evaluate(FIG_TIP, k):
                    out.append(f'{w}: figure {k + 1} shows no read-out under the pointer')
            pg.keyboard.press('Escape')
            pg.wait_for_timeout(80)
            after = pg.evaluate(POPUP, i)
            if after.get('open'):
                out.append(f'{w}: Esc did not close it')
            elif not after['focusOnButton']:
                out.append(f'{w}: focus did not return to the button on close')
        except Exception as e:  # noqa: BLE001  (a failed action is a finding, not a crash)
            out.append(f'{w}: {type(e).__name__}: {str(e).splitlines()[0]}')
    return out, len(want)


OVERFLOW = """() => {
  const W = window.innerWidth, out = [];
  const clipped = e => { for (let p = e.parentElement; p && p !== document.body; p = p.parentElement) { const o = getComputedStyle(p).overflowX; if (o !== 'visible') return true; } return false; };
  for (const e of document.querySelectorAll('body *')) {
    const r = e.getBoundingClientRect();
    if (r.width && r.right > W + 1 && !clipped(e) && getComputedStyle(e).position !== 'fixed')
      out.push(e.tagName.toLowerCase() + (e.id ? '#' + e.id : '') + (e.className && typeof e.className === 'string' ? '.' + e.className.split(' ')[0] : '') + ' right=' + Math.round(r.right));
  }
  return out;
}"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('page', help='rendered dashboard HTML')
    ap.add_argument('--out', help='screenshot directory (default: <page>_shots next to the page)')
    a = ap.parse_args()
    page = pathlib.Path(a.page).resolve()
    if not page.exists():
        sys.exit(f'no such page: {page}')
    out = pathlib.Path(a.out) if a.out else page.with_name(page.stem + '_shots')
    out.mkdir(parents=True, exist_ok=True)
    url = page.as_uri()
    problems, lines = [], []
    n_callouts = 0   # panels with a call-out (the data's count, from the first view)

    def watch(pg, sink):
        pg.on('pageerror', lambda e: sink.append('page error: ' + str(e)))
        pg.on('console', lambda m: sink.append(f'console {m.type}: {m.text}') if m.type in ('error', 'warning') else None)

    with sync_playwright() as p:
        b = p.chromium.launch()
        # ---- views: errors, overflow, screenshots ----
        for name, w, h, cs in VIEWS:
            ctx = b.new_context(viewport={'width': w, 'height': h}, color_scheme=cs)
            pg = ctx.new_page()
            errs = []
            watch(pg, errs)
            pg.goto(url)
            pg.wait_for_timeout(600)
            rp = rendered_problems(pg)
            ov = pg.evaluate(OVERFLOW)
            pg.screenshot(path=str(out / f'{name}_top.png'))
            pg.evaluate("() => { const c = document.getElementById('charts'); if (c) window.scrollTo(0, c.getBoundingClientRect().top + scrollY - 120); }")
            pg.wait_for_timeout(250)
            ov += [o for o in pg.evaluate(OVERFLOW) if o not in ov]
            pg.screenshot(path=str(out / f'{name}_charts.png'))
            n_err = len(errs)
            cp, n_info = callout_checks(pg, name, out)
            n_callouts = max(n_callouts, n_info)
            lines.append(f'{name:12s} {w}x{h}: rendered {"ok" if not rp else "NO"}, errors {n_err}, overflow {len(ov)}' + (f' ({"; ".join(ov[:4])})' if ov else '')
                         + f'; call-outs {n_info} opened, {len(cp)} problems, errors while open {len(errs) - n_err}')
            problems += [f'{name}: {e}' for e in rp + errs] + [f'{name}: overflow {o}' for o in ov[:10]] + cp
            ctx.close()

        # ---- controls, at desk light ----
        ctx = b.new_context(viewport={'width': 1400, 'height': 1000}, color_scheme='light')
        pg = ctx.new_page()
        pg.set_default_timeout(5000)   # a missing control fails its step in 5 s, not 30
        errs = []
        watch(pg, errs)
        pg.goto(url)
        pg.wait_for_timeout(600)
        done = []
        overlaps = []
        # default config order on first open (fresh context: no saved state): legend and table rows oldest first
        want = default_order(pg.evaluate("() => JSON.parse(document.getElementById('data').textContent)") or {})
        order0 = pg.evaluate(ORDER)
        problems.extend(order_problems(order0['legend'], want, 'legend order') + order_problems(order0['rows'], want, 'table row order'))

        def step(label, fn):
            n0 = len(errs)
            try:
                fn()
                pg.wait_for_timeout(60)
            except Exception as e:  # noqa: BLE001  (a failed action is a finding, not a crash)
                errs.append(f'{label}: {type(e).__name__}: {str(e).splitlines()[0]}')
            if len(errs) > n0:
                problems.extend(f'{label}: {e}' for e in errs[n0:])
            done.append(label)

        vals = lambda sel: pg.eval_on_selector_all(sel, 'es => es.map(e => e.value || e.dataset.v)')
        # click the i-th element matching sel (ids in the data may hold characters a CSS selector cannot)
        nth = lambda sel, i: pg.query_selector_all(sel)[i].click()
        metrics, axes = vals('#metric option'), vals('#xmode button')

        def pick_metric(m, x):
            pg.select_option('#metric', m)
            pg.wait_for_timeout(40)
            overlaps.extend(f'metric {m} on {x}: {o}' for o in pg.evaluate(OVERLAP) if f'{m}: {o}' not in overlaps)
        for xi, x in enumerate(axes):
            step(f'x axis {x}', lambda xi=xi: nth('#xmode button', xi))
            for m in metrics:
                step(f'metric {m} on {x}', lambda m=m, x=x: pick_metric(m, x))
        if axes:
            step('back to the first x axis', lambda: nth('#xmode button', 0))
        if metrics:
            step('back to the first metric', lambda: pg.select_option('#metric', metrics[0]))
        colours = vals('#colorBy option')
        for c in colours:
            step(f'colour by {c}', lambda c=c: pg.select_option('#colorBy', c))
        step('colour by config again', lambda: pg.select_option('#colorBy', index=0))
        for si, s in enumerate(pg.eval_on_selector_all('#statusF .chip', 'es => es.map(e => e.dataset.s)')):
            step(f'status chip {s} off', lambda si=si: nth('#statusF .chip', si))
            step(f'status chip {s} on', lambda si=si: nth('#statusF .chip', si))
        for sel, nm in (('#onlyF .chip', 'only chip'), ('#knobF .chip', 'knob-filter chip')):
            if pg.query_selector(sel) and pg.is_visible(sel):
                step(nm + ' on', lambda sel=sel: pg.click(sel))
                step(nm + ' off', lambda sel=sel: pg.click(sel))
        for cb in ('#showEvals', '#showLine'):
            if pg.is_visible(cb):
                step(f'toggle {cb}', lambda cb=cb: pg.click(cb))
                step(f'toggle {cb} back', lambda cb=cb: pg.click(cb))
        for ki, k in enumerate(pg.eval_on_selector_all('#tbl thead th', 'es => es.map(e => e.dataset.k)')):
            step(f'sort {k}', lambda ki=ki: nth('#tbl thead th', ki))
        nsel = lambda: pg.eval_on_selector_all('#tbl tbody tr.sel', 'es => es.length')
        leg = pg.eval_on_selector_all('#legend button[data-cid]:not(.base)', 'es => es.map(e => e.dataset.cid)')
        if leg:
            if pg.query_selector('#legend details.lgmore:not([open]) summary'):   # many configs: the legend is folded
                step('unfold the legend', lambda: pg.click('#legend details.lgmore summary'))
            step('select via legend', lambda: nth('#legend button[data-cid]:not(.base)', 0))
            if nsel() != 1:
                problems.append(f'select via legend: {nsel()} table rows selected, expected 1')
            rows = pg.eval_on_selector_all('#tbl tbody tr[data-cid]:not(.sel)', 'es => es.map(e => e.dataset.cid)')
            if rows:
                step('select via table row', lambda: nth('#tbl tbody tr[data-cid]:not(.sel) td.cid', -1))
                if nsel() != 2:
                    problems.append(f'select via table row: {nsel()} rows selected, expected 2')
        # call-outs: Esc closes the open one and leaves the selection alone; a click outside and the close button close
        # it (focus back on its button); a second panel's replaces the first; Enter opens it and arrow keys move a
        # figure's read-out
        abt = pg.query_selector_all('#charts .panel button.about')
        n_callout = 0
        if abt:
            is_open = lambda: pg.evaluate(POPUP, 0).get('open')

            def open0():
                abt[0].click()
                pg.wait_for_timeout(120)

            def esc_keeps_selection():
                n0 = nsel()
                open0()
                pg.keyboard.press('Escape')
                pg.wait_for_timeout(80)
                if is_open():
                    problems.append('call-out: Esc did not close it')
                if nsel() != n0:
                    problems.append(f'call-out: Esc also changed the selection ({n0} -> {nsel()} rows selected)')

            def outside():
                open0()
                pg.mouse.click(3, 3)   # the page's top-left corner: the popover keeps 12 px from the viewport edges
                pg.wait_for_timeout(80)
                if is_open():
                    problems.append('call-out: a click outside did not close it')

            def close_button():
                open0()
                pg.click('#infoPop .ipop-x')
                pg.wait_for_timeout(80)
                st = pg.evaluate(POPUP, 0)
                if st.get('open'):
                    problems.append('call-out: the close button did not close it')
                elif not st['focusOnButton']:
                    problems.append('call-out: focus did not return to the button after the close button')

            def one_at_a_time():
                open0()
                abt[1].evaluate('b => b.click()')   # the first call-out may cover the second button
                pg.wait_for_timeout(120)
                st0, st1, want = pg.evaluate(POPUP, 0), pg.evaluate(POPUP, 1), pg.evaluate(INFO_WANT)
                n_open = pg.evaluate("() => document.querySelectorAll('[role=dialog]:not([hidden])').length")
                if n_open != 1 or st1.get('heading') != str(want[1][1]).translate(BIDI) or st0.get('expanded') != 'false':
                    problems.append(f"call-out: opening a second did not replace the first ({n_open} open, heading "
                                    f"{st1.get('heading')!r}, first button expanded {st0.get('expanded')!r})")
                pg.keyboard.press('Escape')

            def keyboard():
                abt[0].focus()
                pg.keyboard.press('Enter')
                pg.wait_for_timeout(120)
                if not is_open():
                    problems.append('call-out: Enter on the button did not open it')
                    return
                svg = pg.query_selector('#infoPop .ifig svg')
                if svg:
                    svg.focus()
                    pg.keyboard.press('ArrowRight')
                    pg.wait_for_timeout(60)
                    if not pg.evaluate(FIG_TIP, 0):
                        problems.append('call-out: a focused figure shows no read-out after an arrow key')
                pg.keyboard.press('Escape')

            for label, fn in (('call-out: Esc closes it and keeps the selection', esc_keeps_selection),
                              ('call-out: a click outside closes it', outside), ('call-out: the close button', close_button),
                              ('call-out: keyboard', keyboard)) + ((('call-out: one at a time', one_at_a_time),) if len(abt) > 1 else ()):
                step(label, fn)
                n_callout += 1
                if is_open():   # leave none open for the next step
                    pg.keyboard.press('Escape')
        dr = pg.query_selector('#drawer')
        if dr and dr.is_visible():
            def toggle():
                c0 = pg.eval_on_selector('#drawer', 'e => e.classList.contains("collapsed")')
                pg.click('#stToggle')
                pg.wait_for_timeout(60)
                if pg.eval_on_selector('#drawer', 'e => e.classList.contains("collapsed")') == c0:
                    problems.append('drawer toggle: collapsed state did not change')
            step('drawer toggle', toggle)
            step('drawer toggle back', toggle)
        # x zoom: a drag across the first panel sets a window (inputs filled, 'zoomed' in the x title); double-click
        # clears it; a typed range sets one; the full button clears it
        if pg.query_selector('#xrange') and pg.is_visible('#xrange') and pg.query_selector('.panel .fig'):
            xr = lambda: pg.evaluate("() => [document.getElementById('xlo').value, document.getElementById('xhi').value, "
                                     "[...document.querySelectorAll('.panel .pn')].some(t => t.textContent.includes('x zoomed'))]")

            def drag():
                f = pg.query_selector('.panel .fig')
                f.evaluate('e => e.scrollIntoView({block: "center"})')
                pg.wait_for_timeout(50)
                bb = f.bounding_box()
                y = bb['y'] + bb['height'] * 0.5
                pg.mouse.move(bb['x'] + 44 + (bb['width'] - 102) * 0.2, y)
                pg.mouse.down()
                pg.mouse.move(bb['x'] + 44 + (bb['width'] - 102) * 0.5, y, steps=6)
                pg.mouse.up()
                pg.wait_for_timeout(60)
            step('x zoom: drag on panel 1', drag)
            z = xr()
            if not (z[0] and z[1] and z[2]):
                problems.append(f'x zoom: a drag across panel 1 set no window (inputs {z[:2]}, x-zoomed caption {z[2]})')
            overlaps.extend(f'x zoom: {o}' for o in pg.evaluate(OVERLAP))
            step('x zoom: double-click resets', lambda: pg.dblclick('.panel .fig'))
            if any(xr()):
                problems.append(f'x zoom: double-click left the window {xr()}')
            step('x zoom: typed range', lambda: (pg.fill('#xlo', '0'), pg.fill('#xhi', '1'), pg.press('#xhi', 'Enter')))
            if not xr()[2]:
                problems.append('x zoom: a typed range 0 to 1 did not zoom')
            step('x zoom: full', lambda: pg.click('#xfull'))
            if any(xr()):
                problems.append(f'x zoom: the full button left the window {xr()}')
        # y zoom: a typed range applies to every panel ('y zoomed' in every caption); auto clears it; a shift-drag down
        # panel 1 sets that panel's own window (its caption only, no x window); double-click clears it
        if pg.query_selector('#yrange') and pg.is_visible('#yrange') and pg.query_selector('.panel .fig'):
            yz = lambda: pg.evaluate("() => [...document.querySelectorAll('.panel .pn')].map(t => t.textContent.includes('y zoomed'))")
            step('y zoom: typed range', lambda: (pg.fill('#ylo', '0.01'), pg.fill('#yhi', '100'), pg.press('#yhi', 'Enter')))
            z = yz()
            if not (z and all(z)):
                problems.append(f'y zoom: a typed range 0.01 to 100 did not mark every panel y zoomed ({sum(z)} of {len(z)})')
            overlaps.extend(f'y zoom: {o}' for o in pg.evaluate(OVERLAP))
            step('y zoom: auto', lambda: pg.click('#yfull'))
            if any(yz()) or pg.input_value('#ylo') or pg.input_value('#yhi'):
                problems.append(f'y zoom: the auto button left a window (y-zoomed captions {yz()})')

            def ydrag():
                f = pg.query_selector('.panel .fig')
                f.evaluate('e => e.scrollIntoView({block: "center"})')
                pg.wait_for_timeout(50)
                bb = f.bounding_box()
                x, ih = bb['x'] + bb['width'] * 0.5, bb['height'] - 52
                pg.keyboard.down('Shift')
                pg.mouse.move(x, bb['y'] + 26 + ih * 0.3)
                pg.mouse.down()
                pg.mouse.move(x, bb['y'] + 26 + ih * 0.7, steps=6)
                pg.mouse.up()
                pg.keyboard.up('Shift')
                pg.wait_for_timeout(60)
            step('y zoom: shift-drag on panel 1', ydrag)
            z = yz()
            if not (z and z[0] and not any(z[1:])):
                problems.append(f'y zoom: a shift-drag down panel 1 did not set its own window only (y-zoomed captions {z})')
            xw = pg.evaluate("() => [document.getElementById('xlo').value, document.getElementById('xhi').value]")
            if any(xw):
                problems.append(f'y zoom: the shift-drag also set an x window {xw}')
            overlaps.extend(f'y zoom: {o}' for o in pg.evaluate(OVERLAP))
            step('y zoom: double-click resets', lambda: pg.dblclick('.panel .fig'))
            if any(yz()):
                problems.append(f'y zoom: double-click left a window (y-zoomed captions {yz()})')
        shown = 0
        figs = pg.query_selector_all('.panel .fig')
        drawn = pg.eval_on_selector_all('.panel .fig svg', 'es => es.map(s => [...s.querySelectorAll("path")].some(q => !q.classList.contains("hl") && !q.classList.contains("hd") && q.getAttribute("d")))')
        for i, f in enumerate(figs):
            def hov(f=f):
                f.evaluate('e => e.scrollIntoView({block: "center"})')
                pg.wait_for_timeout(50)
                bb = f.bounding_box()
                # a point of the panel not covered by the fixed run-details drawer
                for fx in (0.5, 0.3, 0.15, 0.7):
                    x, y = bb['x'] + bb['width'] * fx, bb['y'] + bb['height'] * 0.5
                    if f.evaluate('(e, p) => e.contains(document.elementFromPoint(p[0], p[1]))', [x, y]):
                        break
                pg.mouse.move(x, y)
            step(f'hover panel {i + 1}', hov)
            vis = pg.evaluate('i => !document.querySelectorAll(".panel .tip")[i].hidden', i)
            shown += vis
            if drawn[i] and not vis:
                problems.append(f'hover panel {i + 1}: no tooltip over a panel with drawn series')
        pg.mouse.move(2, 2)
        if leg:
            step('Esc', lambda: pg.keyboard.press('Escape'))
            if nsel():
                problems.append(f'Esc: {nsel()} rows still selected')
        step('Reset', lambda: pg.click('#reset'))
        st = pg.evaluate("() => [document.getElementById('metric').value, [...document.querySelectorAll('#xmode button')].find(b => b.getAttribute('aria-pressed') === 'true')?.dataset.v]")
        if metrics and axes and st != [metrics[0], axes[0]]:
            problems.append(f'Reset: metric/x axis {st}, expected {[metrics[0], axes[0]]}')
        order1 = pg.evaluate(ORDER)   # Reset returns the table (sorted by every header above) to the default order
        for k, what in (('rows', 'table row order'), ('legend', 'legend order'), ('words', 'row-order caption')):
            if order1[k] != order0[k]:
                problems.append(f'Reset: {what} differs from the first open ({str(order1[k])[:80]} vs {str(order0[k])[:80]})')
        step('screenshot after controls', lambda: pg.screenshot(path=str(out / 'desk_after_controls.png')))
        problems.extend(f'text overlap, {o}' for o in overlaps[:20])
        lines.append(f'controls     {len(done)} actions ({len(metrics)} metrics x {len(axes)} x axes, colour by {len(colours)}, '
                     f'{len(figs)} panels hovered, tooltip on {shown}, {n_callout} call-out interactions): errors {len(errs)}, '
                     f'svg text overlaps {len(overlaps)}')
        b.close()

    print(f'page         {page}')
    print('\n'.join(lines))
    print(f'shots        {out}')
    if problems:
        print(f'RESULT       FAIL, {len(problems)} problem(s):')
        for q in problems[:40]:
            print('  - ' + q)
        sys.exit(1)
    co = (f'; all {n_callouts} panel call-outs opened, drew their figures without overflow or text overlap, and closed'
          if n_callouts else '; the data has no panel call-outs and the page shows no about button')
    print('RESULT       PASS (page drew its data; no page errors, console errors or warnings, overflow, chart text overlap, '
          f'or failed interactions{co}.  Not checked: whether the values shown are right)')


if __name__ == '__main__':
    main()
