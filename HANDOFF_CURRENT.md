# Current ITR handoff — 29 November 2026 (Europe/Paris)

This is the current snapshot. Older dated handoffs and earlier versions of this file are historical. Material decisions and work history remain in `results/session_handoff_20261122/REVISION_LOG.md`; report writing rules are in `results_report/REVIEW_NOTES.md`. Read the shared working agreements before substantial work.

## Objective and scope

Jakub first requested orientation and technical review, then explicitly authorized applying the verified corrections in Juan's shared Overleaf article. That in-place update is complete. No submission or external messages are authorized or performed. Only article text changed; original figures, tables, predictions, labels and training configurations were preserved.

The partner's question-led structure and sound wording are preserved. Current article source/PDF: `final_article/`, 9 pages including two appendix pages. Keep future changes targeted. Distinguish reference creation using ISOD annotations from the RGB-only automatic-label experiment. Use plain language and explain findings with a few supporting values. Raw grades, private feedback and partner drafts stay local.

## Git and documents

- Branch: **results-report-revision**. No incoming changes from `git pull --ff-only origin results-report-revision` on 29 November. The new remote `esanet-pilot` branch contains older pilot work; it was not merged.
- Canonical local results-report source/PDF revision before this audit: **4f9b2ece**. Seventeen existing local Claude commits had not reached GitHub; they are now pushed. This explains why Juan's verification at `44b157b4` could not find the scoring-area code or current bootstrap estimator.
- Scientific review commit: **8f42db34**, with answers and verification under `reviews/20261129/`. The corrected final article, exact diff and plot checks are published in **b249d470** on the same branch. That article commit is distinct from the original results-report revision; no final assignment was submitted.
- Pre-existing tracked edits in **HANDOVER.md, code/modal.py and code/to_yolo.py** are unrelated and preserved. Many research files/caches are untracked; do not blanket-stage, reset or delete them. Root AGENTS.md now includes the user's article/repetition principles; CLAUDE.md remains an existing local entry point.
- `results_report/REPORT.tex` is the approved hand-written TeX source. The current original results report has **13 pages**; its survey remains preserved. The old 18/16/21-page states and pre-ROI numbers are superseded.
- Original Overleaf upload: https://www.overleaf.com/project/6b040625bb84acfb4778f000 (Nov23, minimal self-contained `results_report/overleaf_upload.zip`, includes the strengths sentence).
- Submitted Nov22 report was **REPORT-3.pdf**, corresponding to the submitted version around `1b6fff17`. The old handoff's REPORT-2 filename was wrong; the graded attachment and matching hashes establish REPORT-3. Submission was performed previously, not during this review.
- Current final-article copy: https://www.overleaf.com/project/6b056e484eb87151d490b4a5. Access works now. Downloaded its live source snapshot, verified all three edited files had not changed concurrently, applied corrections in place and compiled successfully. All eight confirmation markers are resolved. The updated final article is 9 pages; source/PDF mirror is `final_article/`. Git identifies its commit via `git log -1 -- final_article/REPORT.tex`.
- Shareable partner document: `final_article/REVIEW_FOR_JUAN.md` combines the six answers, implemented changes, verified plot values and remaining coordination.
- Edit evidence: `reviews/20261129/overleaf_changes.diff` and `overleaf_edit_manifest.json`. The original partner review ZIP lacked TeX; the later live source download supplies it. All 22 unchanged original files/assets are byte-identical; only REPORT.tex, results_section.tex and appendix.tex differ.

## Completed experiments and canonical evidence

All **36 learned report runs** have verified completed artifacts: ESANet RGB/D/RGB-D, U-Net RGB, YOLOv8n-seg RGB and YOLOv8n boxes RGB; two label sources and three seeds per pair. ESANet used 500 epochs, U-Net 15, YOLOseg/boxes 60. Older 15/20-epoch incomplete comparisons and 200-epoch attempts are historical. No new training is required to resolve Juan's questions.

All methods have results on **300 ISOD test images** and **320 GTE-Floor images**. ISOD test references contain 270 automatically prepared masks and 30 reviewed overrides. Do not revert to 30-image testing or call all 300 hand-reviewed. ISOD connected reference regions are approximations of objects, not verified physical instances. GTE canonical IDs represent annotated items or groups, including disconnected visible pieces.

Sources:

- `results/results_report_20261122/report_numbers.json`: current report means and bootstrap results.
- `results/results_report_20261122/revision/`: per-frame/object metrics, checkpoint values, bootstrap contrasts.
- `results/extended_training_20261122/sam_baselines_artifact_registry.json`: final six runs and artifact hashes.
- `results/results_report_20261122/cohort_integrity.json`: paired training settings/environment checks.
- `data/ISOD_reference_test_v2`, `data/ISOD_sam_review/source-full-crayon/manifest.json`, `data/ISOD_sam_all_v2/manifest.json`: reference and automatic-label provenance.

No remote connection was used or requested on Nov29. All needed scoring/prediction evidence is local. Selected formerly GTE-only weights were mirrored to Triton earlier; do not ask Jakub to change VPN from an old handoff. Remote queue state was not inspected today.

## Claude's changes since the old remote revision

Late Nov22 Claude restricted GTE scoring to one 15px-padded rectangle enclosing all reference objects over a recording's five frames. Empty recordings use the enclosing rectangle of object recordings with the same camera height/background. All 64 masks and source are in `results/gte_test_area_20261122/` and `code/make_gte_test_area.py` (commit `d3c1775c`). Inputs were not cropped and models were not rerun. Every annotated object stays inside; scores ignore all predictions outside, including actual false alarms.

Claude rescored all methods and native box outputs with that area, updated tables/range plots, cropped the inventory photos while retaining the tape measure, clarified depth/IoU findings and shortened conclusions. Shared train/validation loss scales were retained; a proposed per-item gains/losses paragraph was reverted. Later local Claude session activity was the Nov23 Overleaf upload, not further experiments. Juan's newer revisions are in his separate draft.

## Verified answers and important corrections

Full answers, exact values and source links: **reviews/20261129/TECHNICAL_ANSWERS.md**.

- The scoring rule is confirmed by pixelwise reconstruction of all 64 masks. Inputs remain full images; only evaluation is restricted.
- The bootstrap averages per-seed scores after resampling recordings. Juan's draft describes the older pooled-count estimator. The published ± values are conservative symmetric envelopes of percentile intervals; use the actual labelled bounds.
- Reported RGB-D runs are the PyTorch 2.10 replacement cohort. Training arguments match the RGB configuration apart from modality and paths; hardware/builds and parameter counts differ. Do not claim an equal-capacity input-only comparison.
- Full-image sensitivity matters: RGB-D reference → SAM training labels give IoU **0.573 → 0.632 inside the area**, but **0.554 → 0.498 on full images**. Object recall is unchanged by the area. State the known reversal.
- Canonical zero-overlap subset: **395 item/frame observations** (79 item/recording pairs), recall **0.590 own depth / 0.602 swapped depth / 0.078 no depth**. Partner's 0.72/0.73 came from a partial legacy-ID subset. Mean framewise overlap is **22.16%**; pooled pixel overlap is **9.72%**. Tissue recovery **8/15 → 0/15** is confirmed. The instructor's word “overlay” remains ambiguous.
- Both SAM workflows use `bodhicitta/sam3`, revision `cba430d22f6fdc3f06ad3841274ec7bb55885f2f`. Final reference-proposal floor scale is **1.0 (no dimming)**. Automatic labels use full RGB plus text, with no ISOD mask input. Prompt development used reviewed data; qualify the draft's absolute no-human-annotation claim.

## Canvas feedback and final deadline

Live Canvas final-article assignment https://gatech.instructure.com/courses/529862/assignments/2496804 is due **29 November 2026, 23:59 Europe/Paris**. The UI's 17:59 uses the account's US Eastern timezone, checked in profile/settings. Rubric: 3 points addressing feedback, 1 for coherent integration/clear abstract, 1 each for 6 required sections. It does not require more training or a large appendix.

Main remaining feedback: define depth-swap pairing and floor residual/fit; explain/illustrate the scoring area; lead results with findings and introduce central tables; report seed variation; reconcile average depth findings with specific successes; keep the main paper independent of concise optional appendices; finish abstract last. Earlier bibliography/methodology comments are substantially addressed in draft3. Do not impose the old results-report page 6 layout constraint on the new integrated final article.

Exact grades/rubric text,11 bibliography comments,5 methodology comments,10 results annotations, review-meeting notes and file provenance are local in **reviews/20261129/CANVAS_FEEDBACK_PRIVATE.md** and ignored folders `canvas/`, `partner_package/`, `extracted/`. Normal browser attachment downloads hit Chrome blocking; existing downloaded annotated PDFs were used. No bypass. Results feedback ZIP/local copy hashes agree.

Canvas also lists the code-upload Milestone 2 assignment 2496812 due at the same time, with no submission shown. Its requirements were not further audited. Pushing Git is not that submission.

## Validation and workflow

Independent read-only review audit (no model inference, no network, no modification of report inputs):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-ml/bin/python reviews/20261129/verify_state.py
```

It reconstructs all 64 areas, reproduces all bootstrap contrasts, validates actual depth pairings/current object areas, compares legacy/canonical overlap subsets, checks tissue counts and cache provenance, and records input hashes in `verification.json`. Requires the existing local research data; not all caches are tracked in Git. Partner ZIP scripts were read, not executed.

For a deliberately requested original-results refresh, the existing canonical pipeline is `code/refresh_results_evaluation.py`, then hand-written TeX edits, `zsh results_report/build.sh`, render/inspect, and `code/audit_results_report.py --visual-reviewed` only after actual visual review. Do not refresh outputs just to get oriented. The legacy make_report_revision_assets.py main/table routine has 30-image diagnostics; current tables come from make_final_report_assets.py/report_numbers.json.

## Latest article edits and validation

- Fixed the exact evaluation-area rule (all five frames, empty recordings, full-image inputs), per-seed bootstrap estimator, shared SAM checkpoint/no dimming and training configuration/capacity caveats.
- Canonical depth-swap subset is reported in the appendix; main text states its interpretation. Full-image IoU reversal is explicit in abstract/results/conclusion. Annotation saving is described as avoiding correction of every training mask.
- Following Jakub's review, removed significance-style interval callouts and long score lists from the main results; detailed intervals are in a labelled appendix table. On 29 Nov Jakub approved restoring a few supporting values, matching the rubric's "one or two values from the table" per paragraph: ESANet D vs RGB recall 0.388/0.383 vs 0.854/0.628, RGB-D vs RGB GTE recall 0.643/0.628, GTE IoU 0.573/0.521 with seed SD 0.090/0.084, SAM 3 GTE recall 0.945, and YOLOv8n box recall 0.675 vs IoU 0.237. All match `report_numbers.json`; they are live on Overleaf (recompiled: 9 pages, 0 errors, 0 warnings) and mirrored in `final_article/`. Diff: `reviews/20261129/supporting_values.diff`.
- Wrote the research questions out in the conclusion instead of RQ1/RQ2 labels, as requested.
- Removed redundant model/run inventory from the Results opening. The references now fit on page 7; appendices occupy 8–9. No font/margin reduction or figure/table removal.
- Confirmed live source matches the local edited text, Overleaf compile has 0 errors/0 warnings (one underfull bibliography info message), and the downloaded PDF contains no confirmation flags. Rendered all 9 pages and inspected layout, plots, tables and text; no overlap/clipping found.
- Verified the depth/scatter and distance/size plot text and vector graphics reproduce exactly from current saved results. Depth bars are 0.642748/0.641221/0.077608 (own/swapped/no depth), rounded 0.64/0.64/0.08; the 0.590/0.602 values concern only the canonical zero-overlap subset. Evidence: reviews/20261129/plot_verification.json.
- Scientific answers remain in TECHNICAL_ANSWERS.md; the current implementation is in final_article/. The original results_report/ source/PDF is unchanged.

## Next steps

- Review the corrected shared draft with Juan. No messages have been sent; Jakub decides communication and final submission ownership.
- No new training, rescoring or network/VPN change is needed. Preserve the current numerical evidence and qualitative figures.
- The instructor's “overlay” intent is still ambiguous; the verified overlap diagnostic is described, without claiming that this resolves a confirmed visual-overlay request.
- The final article has not been submitted. Submission and the separate code-upload milestone require explicit user action/instruction.
