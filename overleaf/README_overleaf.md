# Overleaf project: ordering of scales in network metamaterials

Upload this zip to Overleaf (New Project > Upload Project). It compiles with
pdfLaTeX and BibTeX; no settings need changing.

## Contents

- `main.tex` — the manuscript, Elsevier `elsarticle` class, `preprint` mode
- `references.bib` — 23 references, every one carrying a DOI or an arXiv
  identifier
- `highlights.tex` — the Highlights, which Elsevier takes as a separate file
  at submission
- `figures/` — eight vector figures (PDF)

## Before submission

1. **Funding and the generative-AI declaration.** Both are the author's to
   confirm; the funding section currently carries the standard "no specific
   grant" sentence.
2. **Data availability.** The statement holds a `[repository URL]`
   placeholder. Replace it with the public repository, and consider citing an
   archived snapshot with a DOI alongside it rather than a bare link.
3. **Journal.** The file is set up for the *International Journal of
   Mechanical Sciences*. For another Elsevier journal change the `\journal{}`
   line; for a final-layout check change `[preprint,12pt]` to `[final,5p]`.
4. **Figure naming.** Figures are `figures/fig_*.pdf`. The `fig_` prefix is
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
