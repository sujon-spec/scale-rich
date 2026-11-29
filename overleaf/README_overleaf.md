# Overleaf project: ordering of scales in network metamaterials

Upload this zip to Overleaf (New Project > Upload Project). It compiles with
pdfLaTeX and BibTeX; no settings need changing.

## Contents

- `main.tex` — the manuscript, Elsevier CAS class (`cas-sc`, single column)
- `cas-sc.cls`, `cas-common.sty`, `cas-dc.cls` — the CAS bundle, shipped so
  the project builds anywhere; `cas-dc` is the two-column sibling if a
  final-layout check is wanted
- `references.bib` — 23 references, every one carrying a DOI or an arXiv
  identifier
- `highlights.tex` — the Highlights as a standalone file, which Elsevier takes
  separately at submission. It is generated from the `highlights` environment
  in `main.tex`; edit them there, not here
- `figures/` — eight vector figures (PDF)

## Before submission

1. **Funding and the generative-AI declaration.** Both are the author's to
   confirm; the funding section currently carries the standard "no specific
   grant" sentence.
2. **Data availability.** The repository URL is filled in and live:
   `https://github.com/sujon-spec/scale-rich`, public. What remains is the
   `[Zenodo DOI]` placeholder for the archived snapshot. Do not submit until
   that DOI resolves.
3. **Journal.** The file is set up for the *International Journal of
   Mechanical Sciences*: abstract under 250 words, 6 keywords, numbered
   references, highlights supplied separately, and the declaration section
   titled as IJMS prescribes. For a final-layout check swap `cas-sc` for
   `cas-dc` on the `\documentclass` line.
4. **ORCID.** `\printorcid` is suppressed in the preamble because CAS
   otherwise prints an empty "ORCID(s):" footnote. Add `orcid=...` to the `\author`
   line and delete the suppression.
5. **Figure naming.** Figures are `figures/fig_*.pdf`. The `fig_` prefix is
   not cosmetic: a figure called `main.pdf` collides with the output of
   `main.tex` and the build fails with a confusing xpdf error.

## Regenerating the figures and numbers

Everything numerical comes from `results/*.jsonl` in the parent project, one
JSON record per specimen. The figure scripts in `src/` regenerate every
figure from those records, writing a raster copy for previews and a vector
copy for this package.

`build_package.py` recomputes the headline numbers — the exponent table, the
connectivity range, the cross-check median, the beam ratios and the
localization means — straight from the records, checks that each appears in
`main.tex`, and only then writes the zip. If a campaign is re-run and a
number moves, packaging fails until the manuscript is updated to match.
