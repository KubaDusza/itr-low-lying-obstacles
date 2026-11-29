# Final article

Source mirror of the corrected shared Overleaf draft, updated 29 November 2026:
https://www.overleaf.com/project/6b056e484eb87151d490b4a5

**Shareable review:** [Answers to Juan’s questions and changes made](REVIEW_FOR_JUAN.md).

`REPORT.pdf` is the final PDF downloaded from Overleaf, not the older results-report PDF. It has 9 pages, including two appendix pages. The original `results_report/` submission remains unchanged.

Rebuild locally from the repository root:

```sh
zsh final_article/build.sh
```

The local TeX installation may produce a different PDF binary; the delivered PDF was downloaded from the successful Overleaf build. Standard IEEE template files and all existing figures/tables are included. No external data or model inference is needed to compile.

Only `REPORT.tex`, `results_section.tex` and `appendix.tex` were changed from the downloaded partner source. All 22 other original source/assets are byte-identical. The edits resolve the eight confirmation flags, correct the evaluation-area/bootstrap/checkpoint descriptions, use canonical depth-swap subset values, state full-image sensitivity, qualify the manual-annotation claim and reduce repeated table values. Statistical interval callouts were removed from the main results at Jakub's request, and the conclusion writes the research questions out instead of using RQ1/RQ2 labels. The actual percentile intervals are labelled in an appendix table.

The reviewed changes are in `reviews/20261129/overleaf_changes.diff`; evidence and final PDF/source hashes are in `reviews/20261129/overleaf_edit_manifest.json`. Plot verification in `reviews/20261129/plot_verification.json` reproduces the depth/scatter and distance/size figures exactly from current saved metrics. Initial scientific verification is in `reviews/20261129/TECHNICAL_ANSWERS.md` and `verification.json`. The before snapshot and raw private feedback stay local and ignored by Git.

The shared Overleaf draft was updated in place and compiled with zero errors and zero warnings. Its single bibliography underfull-line info message is not an error. Rendered pages were checked for layout, figures, tables, citations and remaining review flags. No experiments, scores, datasets or figures were changed, and no final assignment was submitted.
