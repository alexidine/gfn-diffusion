"""Markdown with $...$ / $$...$$ LaTeX math -> HTML with MathML (latex2mathml) -> PDF by headless Chrome.
No network: Chrome renders MathML natively.
Usage: python build_pdf.py out.pdf part1.md [part2.md ...]   (parts are concatenated in order)
A formula that latex2mathml cannot convert is reported with its file and line, and the build fails."""
import re, sys, subprocess, pathlib, unicodedata
import markdown
from latex2mathml.converter import convert

CSS = """
@page { size: A4; margin: 20mm 19mm 20mm 19mm;
        @bottom-center { content: counter(page) " / " counter(pages); font-family: Cambria, Georgia, serif; font-size: 8.5pt; color: #666; } }
body { font-family: 'Cambria', 'Georgia', serif; font-size: 10.5pt; line-height: 1.42; color: #111; }
h1 { font-size: 19pt; margin: 0 0 4pt 0; }
h2 { font-size: 14pt; margin: 18pt 0 5pt 0; border-bottom: 1px solid #bbb; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 3pt 0; break-after: avoid; }
h4 { font-size: 10.5pt; margin: 9pt 0 2pt 0; break-after: avoid; }
h2.newpage { break-before: page; }
p { margin: 4pt 0 5pt 0; text-align: justify; hyphens: auto; }
math { font-family: 'Cambria Math', 'STIX Two Math', serif; font-size: 1.04em; }
math[display="block"] { display: block; margin: 0; }
span.eq { display: flex; align-items: center; justify-content: space-between; margin: 6pt 0 6pt 1.2em; break-inside: avoid; }
span.eqno { padding-left: 1em; white-space: nowrap; }
mtd { padding: 1.5pt 0; } mtd + mtd { padding-left: 0.5em; }
mtd[columnalign="left"] { text-align: left; } mtd[columnalign="right"] { text-align: right; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 9pt; break-inside: auto; }
tr { break-inside: avoid; }
th, td { border: 1px solid #aaa; padding: 2pt 4pt; vertical-align: top; text-align: left; }
th { background: #eee; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f3f3f3; padding: 0 1.5pt; }
pre code { background: none; }
pre { background: #f6f6f6; padding: 4pt 6pt; font-size: 8.6pt; white-space: pre-wrap; }
blockquote { margin: 6pt 0; padding: 3pt 8pt; background: #f4f4f4; border-left: 3px solid #999; }
img { max-width: 100%; display: block; margin: 6pt auto; }
.toc ul { list-style: none; padding-left: 1.1em; margin: 1pt 0; } .toc > ul { padding-left: 0; }
.toc a { color: #111; text-decoration: none; }
a { color: #1a4f8a; text-decoration: none; }
#appendix-b-provenance ~ table { font-size: 7.6pt; width: 100%; table-layout: fixed; }
#appendix-b-provenance ~ table td, #appendix-b-provenance ~ table th { padding: 1pt 3pt; overflow-wrap: anywhere; }
#appendix-b-provenance ~ table th:nth-child(1) { width: 30%; } #appendix-b-provenance ~ table th:nth-child(2) { width: 9%; }
#appendix-b-provenance ~ table th:nth-child(3) { width: 36%; } #appendix-b-provenance ~ table th:nth-child(4) { width: 25%; }
"""

SYSPY = r"C:\Program Files\Python311\python.exe"
OPS = re.compile(r"\\(log|exp|det)(?![A-Za-z])\s+(?=[A-Za-z\\])")


ALIGNED = re.compile(r"\\begin\{aligned\}(.+?)\\end\{aligned\}", re.S)
VARIANT = re.compile(r'<(mi|mn) mathvariant="(bold|bold-italic|script|double-struck|fraktur|sans-serif)">(\w)</\1>')
VNAME = {"bold": "BOLD", "bold-italic": "BOLD ITALIC", "script": "SCRIPT", "double-struck": "DOUBLE-STRUCK",
         "fraktur": "FRAKTUR", "sans-serif": "SANS-SERIF"}
LETTERLIKE = {("SCRIPT", "B"): "\u212C", ("SCRIPT", "E"): "\u2130", ("SCRIPT", "F"): "\u2131", ("SCRIPT", "H"): "\u210B",
              ("SCRIPT", "I"): "\u2110", ("SCRIPT", "L"): "\u2112", ("SCRIPT", "M"): "\u2133", ("SCRIPT", "R"): "\u211B",
              ("DOUBLE-STRUCK", "C"): "\u2102", ("DOUBLE-STRUCK", "H"): "\u210D", ("DOUBLE-STRUCK", "N"): "\u2115",
              ("DOUBLE-STRUCK", "P"): "\u2119", ("DOUBLE-STRUCK", "Q"): "\u211A", ("DOUBLE-STRUCK", "R"): "\u211D",
              ("DOUBLE-STRUCK", "Z"): "\u2124"}
DIGITS = "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE".split()


def _aligned_to_array(m):
    body = m.group(1)
    ncol = max(row.count("&") for row in body.split("\\\\")) + 1
    cols = ("rl" * ncol)[:ncol]
    return "\\begin{array}{" + cols + "}" + body + "\\end{array}"


def _variant(m):
    tag, var, ch = m.group(1), VNAME[m.group(2)], m.group(3)
    if (var, ch) in LETTERLIKE:
        return f"<{tag}>{LETTERLIKE[(var, ch)]}</{tag}>"
    try:
        if ch.isdigit():
            name = f"MATHEMATICAL {var} DIGIT {DIGITS[int(ch)]}"
        else:
            name = f"MATHEMATICAL {var} {'CAPITAL' if ch.isupper() else 'SMALL'} {ch.upper()}"
        return f"<{tag}>{unicodedata.lookup(name)}</{tag}>"
    except KeyError:
        return m.group(0)


def _fix(tex):
    tex = ALIGNED.sub(_aligned_to_array, tex.strip()).replace(":=", "\\coloneqq ")
    return OPS.sub(lambda m: "\\" + m.group(1) + "\\,", tex)


def math_to_mathml(md_text, where):
    store, errors = [], []

    def put(m, display):
        tex = m.group(1)
        line = md_text.count("\n", 0, m.start()) + 1
        tag = None
        if display:
            t = re.search(r"\\tag\{([^}]*)\}", tex)
            if t:
                tag, tex = t.group(1), tex[:t.start()] + tex[t.end():]
        try:
            ml = convert(_fix(tex), display="block" if display else "inline")
            ml = VARIANT.sub(_variant, ml)
            if display:
                ml = (f'<span class="eq">{ml}<span class="eqno">{"(" + tag + ")" if tag else ""}</span></span>')
        except Exception as e:  # report, do not guess
            errors.append(f"{where}:{line}: {type(e).__name__}: {e} :: {tex.strip()[:120]}")
            ml = "<code>[MATH ERROR]</code>"
        if "merror" in ml:
            errors.append(f"{where}:{line}: merror :: {tex.strip()[:120]}")
        store.append(ml)
        return f"@@MATH{len(store) - 1}@@"

    md_text = re.sub(r"\$\$(.+?)\$\$", lambda m: put(m, True), md_text, flags=re.S)
    md_text = re.sub(r"(?<![\\$])\$(?!\$)(.+?)(?<!\\)\$", lambda m: put(m, False), md_text)
    return md_text, store, errors


def main(dst, parts):
    texts, stores, errors = [], [], []
    for p in parts:
        t = pathlib.Path(p).read_text(encoding="utf-8")
        t, store, errs = math_to_mathml(t, p)
        off = sum(len(s) for s in stores)
        t = re.sub(r"@@MATH(\d+)@@", lambda m: f"@@MATH{int(m.group(1)) + off}@@", t)
        texts.append(t)
        stores.append(store)
        errors += errs
    if errors:
        print("MATH ERRORS:\n" + "\n".join(errors))
        sys.exit(1)
    allstore = [s for st in stores for s in st]
    md = markdown.Markdown(extensions=["tables", "fenced_code", "attr_list", "toc", "footnotes"],
                           extension_configs={"toc": {"toc_depth": "2-3", "title": ""}})
    body = md.convert("\n\n".join(texts))
    body = re.sub(r"@@MATH(\d+)@@", lambda m: allstore[int(m.group(1))], body)
    srcdir = pathlib.Path(parts[0]).resolve().parent  # image paths are relative to the markdown parts
    body = re.sub(r'src="(?!https?:|file:|/)([^"]+)"', lambda m: f'src="{(srcdir / m.group(1)).resolve().as_uri()}"', body)
    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{pathlib.Path(dst).stem}</title>"
           f"<style>{CSS}</style></head><body>{body}</body></html>")
    out_html = pathlib.Path(dst).with_suffix(".html")
    out_html.write_text(doc, encoding="utf-8")
    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    tagged = pathlib.Path(dst).with_suffix(".tagged.pdf").resolve()
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--generate-pdf-document-outline",
                    f"--print-to-pdf={tagged}", out_html.resolve().as_uri()],
                   check=True, timeout=180, capture_output=True)
    # Chrome's tagged PDF is ~7x larger (accessibility structure tree). Print untagged through the same
    # installed Chrome (playwright, channel='chrome', no download) and copy the bookmarks over.
    try:
        from playwright.sync_api import sync_playwright
        untagged = pathlib.Path(dst).with_suffix(".untagged.pdf").resolve()
        with sync_playwright() as pw:
            br = pw.chromium.launch(channel="chrome")
            pg = br.new_page()
            pg.goto(out_html.resolve().as_uri())
            pg.wait_for_load_state("networkidle")
            pg.pdf(path=str(untagged), prefer_css_page_size=True, print_background=True, tagged=False)
            br.close()
        # bookmarks are copied by PyMuPDF, which lives in the system python (SYSPY), not in this venv
        merge = ("import fitz,sys; t=fitz.open(sys.argv[1]); u=fitz.open(sys.argv[2]); "
                 "assert len(t)==len(u), 'page counts differ'; u.set_toc(t.get_toc()); "
                 "u.save(sys.argv[3], garbage=3, deflate=True)")
        subprocess.run([SYSPY, "-c", merge, str(tagged), str(untagged), str(pathlib.Path(dst).resolve())],
                       check=True, timeout=120, capture_output=True)
        untagged.unlink()
        tagged.unlink()
    except Exception as e:  # keep the tagged build rather than fail
        print("untagged step failed, keeping the tagged PDF:", e)
        tagged.replace(pathlib.Path(dst).resolve())
    print("wrote", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
