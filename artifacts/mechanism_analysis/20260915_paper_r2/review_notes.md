# Final figure review

The assistant opened all five final r2 PNGs using the image-viewing tool. This is
a layout/data-presentation review, not a review of newly rendered robot behavior.

- Main figure: 7.16-inch double-column layout; method colors and marker shapes are
  consistent, uncertainty and the zero reference remain visible. Overall gains
  remain uncertain; pale adjusted intervals crossing zero are not suppressed.
- Seven-axis supplement: all seven official axes, including negative language,
  background and layout effects, are retained on the same scale across controls.
- Task heatmap: all 40 tasks in canonical order; common symmetric scale; exact
  signed values. Cell/row font sizes were increased to 7.2 pt after the first
  inspection. Use at full double-column width, not reduced to one column.
- Evaluation-seed supplement: both seeds use the same scale and show their own
  task-cluster intervals. These are not training replicates.
- Teacher supplement: all 50 clean tasks remain. Availability–performance
  descriptive Spearman correlations are +0.061 (2D) and −0.076 (3D); there is no
  evident monotonic association here, and availability is not teacher accuracy.

`pdffonts` verified embedded TrueType fonts in all five PDFs. `pdftotext -bbox`
found no extracted word outside its page. HTML links resolve locally. PNG exports
were decoded successfully. UID/GID 65534 could read all 40 pre-review package
files. No dependencies were installed.

18 CPU tests passed (`cpu_tests.xml`), including actual-source checks:
63 archived rows reproduce exactly (success counts, four-cell tables, effect
sizes and cluster CI limits; maximum numerical difference 0.0). Holm families
are deliberately recomputed as 3 overall and 21 axis comparisons in the new
analysis, not substituted into the historical reports.

Publication recommendation: use `mechanism_viewpoint_main.pdf` for exploratory
component/perturbation analysis, with `captions_en.md`. The figure does not prove
causal visual–action consistency. Keep the weaker corrected interactions and
historical-protocol qualifications in the text. Only the 2D-only interaction's
three-comparison adjusted interval remains above zero, and its lower limit
(+0.076 pp) is close to zero.

No camera-intervention figure has been fabricated. The 80-state manifest is
prepared, but a directly archived complete simulator snapshot was not found in
the selected record directories. Shared-state recovery and current task-specific
GPU allocation still need resolution before any new action-only probe.
