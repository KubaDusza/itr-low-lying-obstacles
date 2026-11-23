# Current project handoff — 2026-11-22

This is the active entry point. Earlier Codex/Claude handoffs and the full revision history are preserved; their pending-job and old-test-subset states are superseded.

## Completed

- All **36 learned runs** are complete, including the final six automatic-SAM-label U-Net/YOLOv8n-seg runs. Every model/label-source pair has three seeds.
- Final restarted jobs **21782791 / 21782792** all exited **0:0**. U-Net:15 epochs, chosen11/8/4. YOLOv8n-seg:60-epochs, chosen `epoch45.pt / epoch45.pt / epoch40.pt` (filenames are zero-based). Checkpoint selection used reference validation data, not test scores.
- All methods have evaluation on **300 ISOD test images** and **320 GTE-Floor images**. ISOD v2 references are270 assisted masks plus30 reviewed overrides; never revert to the earlier30image evaluation.
- The final report includes both new rows, their numerical discussion, and both-label-source RGB training curves. The earlier36 runs/table mismatch is fixed.
- Main results/conclusion remain within the first six pages; references are on page6. Appendices have been repaginated to keep headings with content and make examples readable. The approved survey is unchanged.
- Scratch cleanup removed44obsolete optimizer/resume/gate/duplicate checkpoints, freeing **656 MiB**. Selected models, datasets, current60-epoch runs and active outputs were preserved. Exact deletion audit: `results/scratch_cleanup_20261122/scratch_cleanup_20261122.json`.
- No further GTE access is needed. All 12formerlyGTE-only ESANet checkpoints are mirrored on Triton. New SAM baseline outputs are on Triton home, avoiding the full scratch quota.

## Final results to remember

Three-seed means, reference → automaticSAM labels:

| Model | ISOD object recall | GTE object recall | GTE pixel IoU | GTE component F1 |
|---|---|---|---|---|
| U-Net | .750 → .733 | .464 → .472 | .487 → .559 | .388 → .357 |
| YOLOv8n-seg | .751 → .747 | .600 → .662 | .450 → .578 | .522 → .514 |

On ISOD, all label-source differences in object recall are within.02; pixel IoU changes by−.04to+.02. These are not claims of identical mask accuracy. DirectSAM has the highest componentF1 (.829ISOD / .673GTE) and GTE recovery .945, but costs183ms ontheH200 partition versus4ms forYOLO boxes.

Source of truth: `results/results_report_20261122/report_numbers.json`. Paired recording-bootstrap contrasts: `revision/bootstrap_contrasts.json`. New model metadata and hashes: `results/extended_training_20261122/sam_baselines_artifact_registry.json`. Paired-source environment/optimizer checks: `results/results_report_20261122/cohort_integrity.json`.

## Canonical workflow

From repository root:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/private/tmp/itr-mpl .venv-ml/bin/python code/refresh_results_evaluation.py
```

This runs GTE scoring, full300 ISOD scoring, bootstrap, numeric collection and assets, with logs in `results/results_report_20261122/final_refresh/`. Update hand-written prose from the numeric JSON, then:

```sh
zsh results_report/build.sh
.venv-ml/bin/python code/audit_results_report.py --visual-reviewed
```

Use `--visual-reviewed` only after actually rendering/inspecting the current PDF. The audit verifies36completed runs,300/320frame coverage, actual schedules, source preservation, references, fonts and layout anchors.

The older `make_report_revision_assets.py` main/table routine and `revision/domain_comparison.json` include legacy30frame diagnostics and are not the canonical report pipeline. Current tables come from `make_final_report_assets.py` and `report_numbers.json`.

## User decisions to preserve

Read `results_report/REVIEW_NOTES.md`: one integrated experiment design; finding-based results (depth / automatic labels / masks-boxes-cost); concise plain language; no edit-history or formatting-fix prose in the paper; no “teacher” or “condition” group jargon; clear label names; short captions. Retain all scientific limits in the conclusion. Do not force an equivalence claim if the metrics differ. Preserve the survey and TeX workflow. Do not submit the assignment or message anyone.

User-stated deadline from the Claude session:23:59 on November 22, Europe/Paris; the Canvas wording differs and user is aware. Nothing has been submitted.

## Storage / Git

- Worktree branch: **results-report-revision**. Do not switch to/reset the older `/private/tmp/itr-sam-v2-publish` worktree.
- Triton: `duszaj1@code.triton.aalto.fi`; selected GTE weights `~/itr_weights/esanet_gte`; other runs under `/scratch/work/duszaj1/itr_extended_20261122/runs`.
- NewSAM U-Net/seg runs are symlinked to `~/itr_runs/unet_logged_sam_s*` / `~/itr_runs/yoloseg_e60_sam_s*`. Large weights stay there; report outputs are local.
- Current/new test-reference masks are `data/ISOD_reference_test_v2` (annotations only). Baseline frozen training/validation/SAM manifests exactly match the already-published `codex/sam-v2-overnight` branch.
- Keep model weights, raw RGB/depth, prediction caches, Python envs, build intermediates and raw conversation archives out of Git. Curate code, annotations, metadata, histories, final numeric evidence and PDF.
- Unrelated legacy code modifications may still be in the main workspace; do not reset or blanket-stage them.

## History and remaining work

`results/session_handoff_20261122/REVISION_LOG.md` records material changes. Full visible Codex and Claude conversation/tool archives are local in that folder, ignored byGit; export manifests provide hashes and record counts. Private reasoning/system instructions/binary images are excluded. See its README for refresh commands.

Remaining project/final-article work is listed as future work in the report: validated physical dimensions/heights, prop-aware ignore regions, on-robot timing, more environments, and better verified individual-instance labels. Those are not unfinished training jobs for this results-report round.

## Latest visual/wording review

Distance/size plot legend moved outside panels; configuration table now says three seeds per label source. Label creation uses plain wording and explicitly distinguishes reviewed and unreviewed masks. Methodology diff against the saved October 25 source: `results_report/methodology_changes.pdf` (red deletions/green additions, no annotations), with exact `.diff` and source hashes alongside. No experiment or numeric changes; report remains 18 pages and passed another rendered review/audit.

## Current appendix and ISOD update (supersedes18-page status)

Report now **16 pages**; main/results/references still end on6. Appendix keeps all training curves, per-item rows and seed SDs but removes duplicated means/secondary tables and unnecessary prose. Checkpoint markers (seed0circle/1triangle/2square) and `checkpoint_table.tex` show all36selected epochs and validation scores; exact values/losses in `revision/checkpoint_values.json`.

New ISOD size/estimated-depth figure is in AppendixA. It uses300frames and4119connected reference regions, **not verified SAM physical-object instances**. Ten regions with<50%positive depth are excluded from depth bins. All9reference-ESANet coverage totals exactly match canonical test scores. Source/evidence: `code/make_isod_scale_analysis.py`, `results/results_report_20261122/isod_scale/`. Canonical refresh now regenerates it. Train/val reference-instance exports cover1700frames; test instance IDs have not been verified/exported. Partner's original size/range analysis was also only GTE. RGB/RGB-D recall is lower for small ISOD regions but not monotonic with estimated depth. Do not claim this measures physical dimensions or object count.

Numeric table highlighting uses comparable label-source groups, includes displayed ties, and uses minima for errors/cost. Configuration/checkpoint/SD tables are not rankings. No existing aggregate metric or model changed.

## Current PDF:13pages (supersedes16-page status)

Removed the entire extra failure-analysis appendix, including the isolated-region gallery and two cable panels. Existing main cloth comparison and all-seed verification are retained; no new cloth figure was added. Removed the cost appendix, memory/parameter and forward-only timing tables. Its core two-row SAM/YOLO CPU/GPU end-to-end latency comparison is now in AppendixB, with brief setup details. User wants only evidence serving the report's main story. Original assets/data remain in Git; no experiments or scores changed. Audit/render checks passed; main results/references still end on6.

## Latest numerical presentation update

Performance comparisons in prose now use signed deltas; absolute scores stay in tables. Bootstrap now computes each seed's score separately before averaging (matching table means), rather than pooling seeds before IoU division. GTE RGB-D−RGB IoU is **+0.068 [95%CI +0.030,+0.104]**, superseding historical +0.069 wording. Audit asserts all finite arm estimates match the table means. No predictions/training/checkpoints/table metrics changed; current report13pages. See revision log for details.

## Latest wording/verification

Confidence intervals are written explicitly (“95% confidence interval: lower to upper”), attached to each metric; no bracket shorthand. Added that detections of real but unannotated floor objects can be useful for navigation, while incomplete references penalize them. Bootstrap now applies the same pixel exclusions as canonical scores as well as the same mean-of-seed estimator. Audit proves every finite arm point equals the table mean. Both datasets' absolute model metrics are unchanged. Regenerated the inline methodology diff after its interval-wording edit. Current13-page PDF and refreshed diff were rendered/reviewed; all checks passed.

## 2026-11-22 ~23:00 CET (Claude, after Codex cut-off)

- Codex's last uncommitted edits (signed deltas, explicit CIs, Fig. cloth paragraph, "higher pixel IoU can hide missed obstacles", recap removed from conclusion, compact cost table) were kept.
- Conclusion had lost all strengths/limitations (rubric item). Replaced Codex's stray capacity line with one plain paragraph: depth test compares three versions of one network; every result checked on a second dataset/camera/room; limits = GTE-Floor is one room with seven object sets, images not a driving robot, object heights not measured. Future work aligned (measured heights, tests on the driving robot, prop ignore regions, better SAM-label training). Jakub rejected the earlier detailed limitations (test-reference agreement numbers etc.) as irrelevant — keep this short version.
- Removed the forced \clearpage after the State of the Art: methodology now starts on page 2 (Jakub noticed the split). Moved the cloth figure before the distance figure in the source so both land on page 5 with the results (cloth is now Fig. 3, distance Fig. 4; refs are \ref so text is consistent). Conclusion + references on page 6; appendices start page 7; 13 pages total.
- Methodology-feedback cropping comment: Appendix A object photos are already compact strips sharing the page; considered addressed.
- Object-set gallery (Appendix A) is now cropped per the methodology reviewer's comment, keeping the tape measure in every panel: `code/make_object_sets_cropped.py` writes `results_report/figures/object_sets.png` (methodology_report figure untouched). Three panels per row. Report still 13 pages.
- Appendix C now defines box AP in one plain sentence. Object-set crops loosened for cables, tape rolls and hex keys. Audit survey check ignores \clearpage/\newpage (layout only). Everything Codex had pending at its cut-off (Fig. cloth paragraph, pixel-IoU vs missed-object finding, depth-mismatch finding, cropping comment, handoff) is done.
- ~23:05: Conclusion rewritten to answer the two questions directly (depth: no average gain, helps raised same-colour objects; SAM labels: can replace hand-corrected labels), then limitations (one room/seven sets; images not driving robot; no measured heights; semi-automatic, partly hand-checked references; reference style affects pixel IoU — ISOD fills some cable loops, GTE props unannotated; GTE cable references were checked and trace cables precisely) and future work (heights; robot in more rooms). SAM-latency sentence removed from conclusion.
- All 15 references checked against Google Scholar's generated BibTeX: 14 identical; SegmentMeIfYouCan replaced with Scholar's entry (key `chan2021segmentmeifyoucan`, arXiv 2104.14812).
- New Fig. 5 `figures/depth_iou_findings.pdf` (`make_final_report_assets.depth_and_iou_figure`): (a) RGB-D recall with own/other/no depth, (b) pixel IoU vs object recall. Results text adds SAM-label quality (pixel IoU 0.60 val, 0.73 test). Report 14 pages; references spill to p.7; audit passes (21 figures/tables).
- ~23:10: **GTE-Floor now scored only inside the test area** (Jakub's request: ignore known props — tape measure, wall bin, rest of poster). `code/make_gte_test_area.py` writes per-recording masks `results/gte_test_area_20261122/` = box around the recording's reference objects (all frames) + 15 px; empty recordings use the union of same height/background boxes. `prepare_report_revision.py` now rescores ALL report models (and native boxes) with `valid=area` and clips pixel counts to the area. Object recall unchanged; pixel IoU/F1/false regions changed. Methodology states the rule and that real false alarms outside the area are also dropped (in limitations too). All prose numbers updated (RGB-D−RGB IoU +0.053 [0.012, 0.089]; SAM labels raise GTE pixel IoU for every RGB model; SAM direct GTE F1 0.799). Full-frame backup PDF in Claude scratchpad only. Cropping the input images to the poster (rerun inference) remains future work.
- ~23:25: After test-area rescoring also regenerated Table IV (object-set pixel IoU; recall unchanged) and Fig. 4 (pixel IoU by distance) via `make_report_revision_assets.range_plot()`; Appendix C box AP labelled as full-frame Ultralytics values. Removed the remaining `\newpage` inside the State of the Art (layout only). Report 13 pages: results start p.3, page 4 is a float page (Table III, Figs. 3–4), conclusion p.5, references p.6, appendices p.7. Audit updated: survey check ignores page breaks/whitespace, results may start on p.3, float-only-page note allowed. Audit passes.
- ~23:30: Fig. 5(b) now has a colour legend per model and open-marker legend for label source (circle reference, square SAM 3), plus an Object recall y-label; point labels removed.
- ~23:35: Confidence intervals in the results now written as value ± half-width (larger side of the near-symmetric bootstrap interval, conservative), e.g. boxes +0.045±0.039; methodology says ± values are 95% CIs from resampling GTE-Floor recordings.
- ~23:47 full review: fixed conclusion contradiction (fused model needs a depth input but barely uses objects' own depth — removing depth drops recall to 0.08, so 'relies mainly on color' was wrong); removed duplicate object-set figure pointer in GTE-Floor paragraph; clearer depth-intervention and box sentences. Appendix prose checked, no stale values. Audit passes, 13 pages.
- ~23:45: Final submitted version on Canvas = REPORT-2.pdf (= commit 1b6fff17 PDF). Tried and reverted at Jakub's request: separate training/validation loss scales in ESANet curves (keep shared scale); per-item "where RGB-D helps/hurts" paragraph (judged weak — possible later work: per-item gains on raised/pale items such as carpenter's square +0.18, eye bolt +0.17, tissue +0.12; losses on small dark/thin items such as keycap puller −0.38, screw pile −0.22; needs qualitative figures). Missing CPU/GPU timings for all models also left for the final article.
- 2026-11-23: Report uploaded to Overleaf as new project 'ITR Results Report (final)' (https://www.overleaf.com/project/6b040625bb84acfb4778f000) from results_report/overleaf_upload.zip (minimal self-contained package, includes strengths sentence = commit fcd43388). Compiles on Overleaf: 13 pages, 0 errors, 1 float-page warning. Partner's original Overleaf project untouched.
