# Half-bridge grounding note

`nsde_grounding.pdf` is built from the markdown parts in `src/` (in file-name order) by `build_pdf.py`: math via latex2mathml, then PDF through the installed Chrome (no downloads). It needs the `csd_mxt_gfn` venv (markdown, latex2mathml, playwright) and PyMuPDF in the system python. From `src/`:

```
python ../build_pdf.py ../nsde_grounding.pdf 00_title.md 01_purpose.md 02_setup.md 03_object.md 04_discrete.md 05_losses.md 06_segments.md 07_readouts.md 08_toys.md 09_trained.md 10_open.md A_reading.md B_provenance.md
```

The build also writes `nsde_grounding.html` next to the PDF; it is not tracked. `fig/make_fixtures_fig.py` regenerates `fig/fixtures.png`. The note is a technical reference (definitions, cited theorems, our derivations, observations), not policy; line numbers in Appendix B refer to the commit stamped on its title page.
