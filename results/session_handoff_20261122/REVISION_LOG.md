# Decision and revision log

This log separates verified artifacts from historical intent reconstructed from the preserved visible conversation. Update it with each material decision, run, result substitution or report revision.

## Verified Git checkpoints (Europe/Paris)

- 2026-11-21 20:57 — `1f49d27e`: reviewed GT versions, quality audits and grouping corrections preserved.
- 2026-11-21 21:31 — `520be72a`: verified scoring and figure jobs chained to Triton experiments.
- 2026-11-22 10:15 — `7043612b`: verified IEEE results draft and paired coverage/localization analysis.
- 2026-11-22 14:36 — `9f7e8321`: native box detector comparison and report revision; short20-epoch experiment.
- 2026-11-22 16:57 — `77bb636d`: six longer box runs, three logged U-Net reruns, complete analysis appendix and actual CPU/GPU cost measurements. Report21pages, results/conclusion5–6. All completed learned conditions use3seeds.

## Historical decisions retained from the conversation

- Adapt submitted survey/methodology in place; preserve useful wording, do not wholesale rewrite or include report-type headings.
- Simplify floor-plane explanation; remove unnecessary training/evaluation implementation detail and textbook metric equations.
- Keep GTE collection concise; remove total/reference-only rows where redundant; retain no-object controls within each background condition.
- Ground-truth assistance and the SAM automatic-label experiment are distinct. Human edits mainly improve obstacle references. RGB-only automatic generation must not read original ISOD annotations.
- Full-image SAM first; no default clipped-image pipeline. Ground-truth assistance can intersect original masks. Automatic-label generation cannot.
- Include low-lying items on the floor, including Lego/crayons; reject furniture/walls/on-desk items. User accepted a large vacuum as an ambiguous retained target.
- Human-reviewed masks persist and must be included in regression audits. Fix clicking/grouping bugs; manual cuts often reflect linked editing fragments.
- Separate duplicate pile parents from constituent instances; disconnected visible parts of one physical item can share an ID.
- Use GPUs on GTE/Triton, not the Mac; respect free/reserved resources; avoid computer-use/photo inspection unless needed.
- Three final SAM prompts: small object on the floor / cable on the floor / things on the floor. Four-prompt version with poop was not the final choice. No negative subtraction in the accepted recipe.
- Analysis must explain depth contribution, range, appearance/contrast, form and failures, with paired RGB/depth/model examples and seed variation. Object recovery matters alongside mask IoU.
- Use standard split/merge-tolerant component evaluation; native box AP is secondary. Do not equate covering a poster with localizing its objects.
- Preserve the partner's sound report structure, graph style, cross-dataset and per-object-set tables. Recalculate current numbers; do not copy their old experiment claims.
- All appendix details requested: training curves, label protocols, full scores, examples, seed consistency, compute cost. Keep captions short and useful.

## 2026-11-22 review after commit77bb636d

User's comments identify report-wide failures, not isolated word substitutions:

- Verify15/20epoch RGB baseline claims. Histories confirm3U-Net reference runs15epochs and3YOLOseg reference runs20epochs.
- Fixed20YOLOseg budget is suspect: all3 selectfinal checkpoint by validationIoU. U-Net last validation losses mostly plateau, but do not claim guaranteed convergence.
- Remove “added detector” / “why add detection?” across methods/results/appendix. Present binary masks, instance masks and boxes as one experiment design.
- Report both evaluation datasets accurately: semantic models have30reviewed ISOD test frames; all models have320GTE frames; box-only model has noISOD test result.
- Thirty reviewed test frames are not a completed full300frame ISOD evaluation. Explicitly mark provisional; remaining270references unfinished. User objects strongly; expanding this remains open.
- Replace “external IoU” with “GTE-Floor pixel IoU” and distinguish mask quality from object recovery.
- Remove plot-formatting/edit-history narration everywhere, including text embedded inside figures. Delete axis-range explanations and “full-resolution” wording from report-facing curve labels/captions. Keep actual scaling correct silently.
- State actual checkpoint criterion in methods/captions, not generic “best model.”
- Record all comments as general review rules and proofread the whole report, not only highlights.

Implemented source/figure revisions are in current workspace; latest build after these changes returned21pages. They need final PDF QA and publishing. Survey source remains verbatim.

## New longer segmentation training

- Aalto reconnected by user; no GTE switch needed.
- Runtime gate21776991 and dependent3seed array21776992 submitted on Triton.
- Controller `code/triton_segmentation_extended.py`; deploy `results/extended_training_20261122/seg_deploy/`.
- Frozen semantic labels unchanged; polygon conversion matches existing policy. Max200 / Ultralytics validation-fitness patience20; final checkpoint selected by pooled validation maskIoU over5epoch saves plusfinal. ExplicitAdamW settings prevent auto-optimizer changes with the longer budget.
- **Not yet verified or incorporated.** Record gate result, actual durations, selected checkpoints and evaluation before changing any report number.

## Handoff preservation

- Local append-only session log found;12compactionevents do not erase earlier visible records from that log.
- Export at about2026-11-22 17:27Paris preserved295user/530assistant messages and4640execution records. Private reasoning/system instructions/binary images excluded; obvious credentials redacted.
- Full visible transcript/execution archives stay local; commit only concise handoff, review rules, manifest and this decision log.
- Latest user instruction: continue autonomously until usage runs out, logging as work proceeds.

### Whole-report review, about17:34Paris

- Runtime gate passed; segmentation seeds0/1 started, seed2 queued. No new segmentation result substituted yet.
- Reviewed approved survey, main results and full appendix prose. Removed repeated edit-history language from methods/training appendix and plot annotations; retained scientific metric/protocol explanations.
- Caught and corrected a factual timing-protocol wording error: preprocessing does not change between CPU/GPU for a given pipeline; precision does. Removed an unsupported causal explanation of the latency-gap change.
- Current build again21pages with results5–6; no extra page caused by method overflow. Final render/audit/push still required after current edits.

### Training scheduling adjustment

- Raised array21776992 throttle from2to3 so the scheduler can allocate a third free GPU if available; resource/QoS limits still apply. No test-based tuning or dataset change.
- Latest report source audit passed21pages,26referenced figures/tables, mainresults5–6, no undefined references/overfull boxes/Type3 fonts; PDF SHA2561076fd27e4815c95183ec0679b0944c34bd7b522e3d0082b8a7f401ae259ad57.

### Further integrated-methodology review

- Removed the review chronology and specific sunglasses/loop correction story from paper-facing methods. Actual70/1330semantic versus85/1315box reference counts remain; detailed correction provenance stays in dataset/handoff records.
- Identified and documented a scientifically relevant target difference: YOLOseg polygon conversion omits contours below20pixel area and degenerate contours; native boxes retain all IDs. Longerseg runs deliberately preserve that existing label policy to isolate training-budget changes.

## Codex resumed Claude handoff, 2026-11-22 evening

- Read HANDOFF_CLAUDE_20261122.md, latest Claude visible messages, current branch commits and current analysis scripts. Active branch is results-report-revision at878db627; not the older publishing worktree branch. Nothing pushed/submitted by this resumed pass.
- Preserve Claude/user decisions: all300 ISOD test references (30reviewed overrides +270assisted); fixed60-epoch YOLO schedules; revised finding-based results; new label group names; no “teacher”/“condition” jargon.
- Verified remote SAM U-Net seeds0/1/2 all complete15epochs, selectedepochs11/8/4. SAM YOLOseg runs are still active/queued; do not assume all6finished. New output dirs symlink toTritonhome afterscratch-quota failures.
- User explicitly authorized removing stale scratch artifacts. Inventory before deletion; keep datasets, current selectedmodels andactive output dirs. Deletions will be recorded in results/scratch_cleanup_20261122.

### Resumed review and cleanup

- All three restarted SAM U-Net runs are VERIFIED and retrieved (15epochs; chosen11/8/4). SAM YOLOseg seed0 is complete60epochs, selectedepoch45; seeds1/2 remain active.
- Removed44verified-stale checkpoint/duplicate files, freeing0.640635GiB. Selected/best full-run models, datasets, current60epoch runs andactiveSAM outputs retained. Exact hashes/paths/reasons in results/scratch_cleanup_20261122/scratch_cleanup_20261122.json.
- Reconciled REVIEW_NOTES.md with Claude/user decisions, removing contradictory old30frame andearly-stopping instructions from active guidance. Historical versions remain in handoffs/Git.
- Tightened a few scientific scopes without changing finding structure: ESANet is one model family, not identicalcapacity; unchanged objectrecall is not unchanged predictions; cloth-miss statement applies tothreeESANet versions; inspected false-region examples are not a population estimate.

### Additional resumed-pass verification

- The remaining large scratch directories are other model/Gemma projects; pdf_check contains unrelated project data, not a disposable Python environment. They were not deleted merely because of their names/age.
- RGB-baseline curve generator previously omitted the two newSAMarms; updated it to plot both label sources with per-seed traces and means. Fixed checkpoint-axis indexing (Ultralytics epoch filenames are zero-based) and handled last.pt selections.
- Flow figure used Type3 fonts because pipeline() was invoked outside its former main() setup; made embedding local to the generator and aligned its labels with the approved source names.
- Scoped the automatic-label claim to RGB+fixed prompts instead of claiming nohumanmasks were used at all (prompt development uses reviewed examples). DirectSAM strength is stated in the actual metrics, not blanket superiority. Final wording will be checked against all36run results.

### Final six-arm integration completed

- All six restarted jobs completed with scheduler exit0:0. Retrieved all300ISOD/320GTE outputs; recorded selected/last weight hashes in sam_baselines_artifact_registry.json.
- Ran canonical five-stage scoring/assets pipeline successfully (GTE44.6s, ISOD30080.8s, bootstrap2.2s, collection0.4s, assets11.9s), then regenerated both-source curves and clean supplementary figures. Full per-step logs preserved.
- New GTE means: U-NetSAM objectrecall.472 versus.464reference, pixelIoU.559vs.487; YOLOsegSAM recall.662vs.600, pixelIoU.578vs.450. ISOD recovery changes staywithin.02 acrossmodels; pixelIoU differences span−.04to+.02. Updated prose instead of retaining an unsupported equal-mask-accuracy claim.
- Included both new SAM rows and curves, robust checkpoint handling and corrected one-based plot positions. Reference/SAM initialization, environments and YOLOhyperparameters matched; validation-label manifests match.
- Added clean appendix section breaks, fitted allseed gallery with its introduction, enlarged cable examples and removed embedded revision/defensive footers. Final draft18pages; main results/conclusion stillwithinpages4–6, references6.
- Canonical active handoff now HANDOFF_CURRENT.md. Historical handoffs retained with pointers; REVIEW_NOTES reconciled; Claude visible/execution archives preserved locally alongside Codex history. No assignment submission.

### Completed evidence/figure consistency pass

- GTE filled-box pixelIoU had been omitted from numeric collection although ISOD reported the same metric. Added aggregate pixelIoU to native-box records and the collector, then reran only GTE preparation/collection/assets (ISOD/bootstrap inputs unchanged). Both datasets now report the same four metrics for every trained model.
- The numerical audit requires three finite values for all four metrics in every model/label arm. Final report keeps the main results/references within six pages; appendix repagination removes orphaned headings and keeps figures in their sections.
- Current300reference masks are curated for Git along with manifest; baseline frozen annotation manifests exactly match the already-published dataset branch. No rawRGB/depth, model binaries, prediction caches or private conversations are staged.

### Final review checkpoint

- Final report18pages, all36runs verified on300ISOD/320GTE; main results/conclusion withinpages4–6 and references6. All23figure/table labels are referenced; no LaTeX warnings/overflows orType3fonts. Survey remains verbatim.
- GTEfilled-box pixelIoU is now.221reference/.236SAM, reported consistently withISOD. All four metrics have three finite seed values for every trained arm.
- Caption wording scopes three-seed averages to trained models; directmethods are fixed. Shortened TableII heading while retaining checkpoint-protocol information below the table.
- Latest active state and continuation commands are in HANDOFF_CURRENT.md. Raw Codex/Claude histories remain local and ignored byGit. No assignment submission or messages to others.

## 2026-11-22 21:48 CET — figure, counts and wording review

- Moved the modality legend outside the distance/size panels: the previous unboxed legend overlapped an actual depth datapoint. Data and uncertainty bars unchanged.
- Configuration table now reports three seeds per label source rather than six total runs; no training changes.
- Replaced reference supervision, SAM supervision, assisted annotations and hazard-unit boxes with direct descriptions. Kept the distinction between masks checked by hand and automatically prepared masks.
- Added a two-page inline methodology text/table/caption diff against the saved October 25 methodology, plus the exact TeX diff and source hashes. Pictures are omitted from the text diff; detailed current settings also appear in Appendices B–C. Survey unchanged.
- Rebuilt the 18-page report and visually checked the changed pages and both diff pages; reran report audit. No new experiment or metric changes.

## 2026-11-22 22:05 CET — shorter appendix, selected checkpoints and ISOD analysis

- Removed the requested four-pixel-fragment sentence without changing evaluation outputs. Shortened the appendix from 12 to 10 pages (whole report18→16): removed duplicate means, retained all seed SDs, all29per-item rows and all curves/examples/cost data; cut secondary error tables and implementation detail. Original evidence remains in Git/local artifacts.
- Marked the selected checkpoint on every training/validation panel (circle/triangle/square = seeds0/1/2). Added epoch/validation-score table for all36runs, validated against recorded selections and histories. Score is obstacle IoU except native-box fitness. Saved exact losses/scores in `revision/checkpoint_values.json`. No checkpoint selection changed.
- Investigated the user's ISOD question: 1700SAM-assisted reference instance exports are train/validation; no verified ISOD test-instance references. The partner's distance/size analysis was also GTE-only. Added an ISOD analysis from all300existing test references/predictions, explicitly counting connected reference regions rather than verified physical instances. No retraining or SAM run.
- ISOD analysis has4119region/frame observations. Size bins<100/100–999/≥1000pixels contain1325/2170/624regions; estimated-depth bins<1/1–2/≥2m contain652/1312/2145regions. Ten regions have<50%valid depth and are excluded from depth bins. Depth is median positive raw millimetres/1000; thin-item readings may be floor. All9ESANet reference model/seed recovery totals exactly match canonical scores. CSV, plots and summary stored under `isod_scale`.
- Smaller ISOD regions are recovered less often; RGB/RGB-D recovery is not monotonic in estimated depth. Added this qualified finding to main text, with the plot fitted beside the inventory in AppendixA; main results still end on6. Corrected the grid wording to distinguish ISOD640×422 from GTE640×362.
- Bold indicates best displayed means within comparable table groups, all displayed ties, and lowest cost per hardware. Configuration/checkpoint/SD tables do not rank larger counts, seed scores or smaller variation as best accuracy. Main14numeric rows and all29per-item rows unchanged after formatting.
- Rebuilt/rendered/reviewed all changed pages; IEEE audit passed, references resolved, no overfull boxes or Type3 fonts.

## 2026-11-22 22:11 CET — remove extra failure appendix and reduce runtime evidence

- User requested removal of AppendixG and questioned the cable figures and long cost appendix. Removed the entire failure-analysis appendix (isolated-region montage and both cable panels). Kept the existing main cloth comparison and its existing all-seed verification; **no new or duplicate cloth figure was added**.
- Runtime is not an explicit rubric requirement, but directly supports the SAM-versus-small-model motivation. Kept only a two-row CPU/GPU end-to-end SAM/YOLO latency table, moved into AppendixB with brief hardware/precision/timing context. Removed peak-memory, model-size and forward-only latency tables from the PDF. Existing measurement files and removed figures remain available in Git.
- Removed all references to the deleted appendix and shortened the main unannotated-prop explanation. Main speed result points directly to the compact table. Avoid claiming SAM is universally impossible in real time: measured server latencies support a relative speed/cost claim.
- Report13pages (formerly16; originally18). Main results/references still finish on6. Rebuilt, visually checked changed pages and reran IEEE/reference/font/36run audit. No scores, training, labels or checkpoint choices changed.

## 2026-11-22 22:19 CET — consistent signed evidence and aligned bootstrap

- User requested a consistent +/−change per metric instead of mixing paired absolute scores and changes in the prose. Updated modality, depth-intervention, automatic-label and box-versus-mask comparisons to signed changes; tables keep absolute three-seed means. Quality checks, counts and direct-method scores remain absolute where no comparison baseline is being stated.
- Verification found an estimator mismatch: bootstrap/text pixel IoU pooled the three seeds before division, whereas tables average per-seed IoU. Changed paired recording bootstrap to retain a seed axis, compute each seed's ratio after resampling, then average the three scores. Still10000paired draws over64recordings; training variation remains reported separately by seed SD.
- GTE RGB-D minus RGB pixel IoU is now+0.068, CI[+0.030,+0.104], replacing+0.069[+0.031,+0.105]. Object-recall point/CI is unchanged(+0.014[−0.019,+0.050]). Absolute seed scores, table means, predictions, checkpoints and training are unchanged. Added audit assertions that every finite bootstrap arm point matches the corresponding table mean within1e-12.
- Signed differences are calculated before rounding, using three decimals for IoU/recall/F1 and two for false regions/frame. Initial consistency audit caught a remaining pixel-domain mismatch; corrected and verified in the following entry before completion.

## 2026-11-22 22:24 CET — explicit confidence intervals and practical interpretation

- User found bracketed intervals unclear. Replaced them throughout main results with explicit “95% confidence interval: lower to upper” attached to the relevant metric/model. Updated the methodology wording and regenerated the two-page inline methodology diff.
- User asked whether detecting the unannotated tape measure/wall-side objects is practically acceptable. Clarified that detection of these real objects is useful for obstacle avoidance while the incomplete references score it as a false region; did not generalize this to all false detections.
- The new estimator audit initially caught a residual difference of a few millionths: legacy per-frame pixel exports include a reference fragment excluded by canonical scoring. Bootstrap now applies the existing canonical pixel domain to those affected frames before resampling. No region-mask/threshold/prediction change. All finite per-arm bootstrap points now match table means within1e-12; GTE and ISOD absolute model metrics are byte-for-value unchanged versus the previous commit.
- Recomputed the paired confidence intervals with mean-of-seed scores; ran the collector to synchronize its stored bootstrap copy. Rebuilt and visually inspected changed main pages and both methodology-diff pages; final report audit passed,13pages, main ends6.


## 2026-11-29 — Final-article orientation and technical verification

- Scope: review Claude's intervening work, pull Git, retrieve Canvas feedback and inspect Juan's downloaded final-article review package. No article edits, new training, external messages or submission.
- `git pull --ff-only origin results-report-revision` found no incoming changes. Published 17 pre-existing local Claude commits through `4f9b2ece`; the missing 15px evaluation-area implementation and current bootstrap are now visible to the partner. Older remote pilot branch was not merged.
- Read recent local Claude session records: Nov23 Overleaf upload was the latest relevant project action; Juan's Nov29 draft is a separate working copy. Package has a 10-page draft with eight confirmation marks and no editable TeX. Partner Overleaf link currently restricted.
- Verified all 64 evaluation-area masks from reference pixels, floor-plane scores, all saved paired-bootstrap contrasts and their agreement with table means. Correct estimator is mean of per-seed ratios, not a ratio after pooling seeds. The report's symmetric ± display is the larger half-width of the original percentile interval.
- Reconciled full-image versus area scores using the same saved predictions: RGB-D reference/SAM IoU 0.554/0.498 on full images versus 0.573/0.632 inside the area. Recommend explicitly reporting this known sensitivity; object recall is unchanged.
- Recomputed depth-swap overlap with canonical instance IDs; all 1,310 item/frame areas match the scoring CSV. Zero-overlap subset is 395 observations, recall 0.590 own / 0.602 swapped. Reproduced the partner's smaller legacy subset (1,160 matches, 325 zero-overlap) to explain the different 0.72/0.73 claim. Framewise mean overlap 22.16%; pooled pixels 9.72%. Tissue case 8/15 own → 0/15 swapped confirmed.
- Confirmed shared SAM checkpoint revision and final floor scale 1.0 (no dimming), while preserving the distinction between reference assistance and RGB-only automatic labels. Confirmed saved parameter counts and matched training arguments, with hardware/environment differences stated.
- Evidence and six technical answers: `reviews/20261129/TECHNICAL_ANSWERS.md`, `verify_state.py`, `verification.json`, and unchanged profile JSON. Independent checks read local artifacts only; partner scripts were not executed. Raw private feedback and downloaded package stay ignored.
- Canvas final-article deadline verified as Nov29 23:59 Europe/Paris (17:59 in the account's US Eastern timezone). Exact feedback, grades and hashes are in the ignored local `CANVAS_FEEDBACK_PRIVATE.md`. Earlier handoff's REPORT-2 submission filename corrected to REPORT-3 using the graded attachment.
- Replaced the conflicting append-only current handoff with one coherent Nov29 snapshot. Preserved unrelated tracked edits and research caches. Remaining work is targeted draft corrections, final-source access/compile/review and user-controlled submission ownership, not more training.


## 2026-11-29 — Corrected the shared final article in place

- User authorized fixing verified issues directly in Juan's now-accessible Overleaf copy. Downloaded a source snapshot, checked the three live files for concurrent changes, applied targeted corrections and retained the partner's structure, plots and existing tables. Only REPORT.tex, results_section.tex and appendix.tex differ from the original 25-file snapshot; the other 22 original files/assets are byte-identical.
- Fixed evaluation-area/empty-recording details, mean-of-per-seed bootstrap description, explicit percentile intervals, SAM checkpoint/no floor dimming, model capacity/training-environment caveats and the manual-annotation claim. Canonical no-overlap depth values are in the appendix; the full-image IoU reversal is stated in abstract/results/conclusion. All 8 confirmation flags are resolved.
- User asked to remove interval-includes/excludes-zero phrases and stop repeating table values. Removed the main significance callouts, reduced numeric score lists, and kept interpretation of depth/cloth/label/box/cost findings. Main Results decimal values decreased 43 → 10; detailed comparisons remain in tables. Added a short labelled CI table, preserving the actual asymmetric intervals.
- User requested written-out questions in conclusions. Replaced RQ1/RQ2 labels with the full questions. Shortened a metric definition to avoid an orphan numeric line; fonts, margins and figures were retained.
- The article is now 9 pages (main and references 1–7, appendices 8–9); the two-reference overflow page is gone. The shared Overleaf build 1a2279d6c77-db1042078c1b418b has 0 errors/0 warnings and one underfull bibliography info message. Downloaded that exact PDF to final_article/REPORT.pdf. Rendered all pages; checked changed pages, tables/plots and the conclusion. No unresolved flags, overlap or clipping found.
- User asked if plot values were current. Reproduced the depth/scatter and distance/size plots from current saved metrics, comparing extracted text and vector graphics exactly. Depth bars: 0.642748 own, 0.641221 swapped, 0.077608 no depth; displayed 0.64/0.64/0.08. This differs from the 0.590/0.602 zero-overlap-subset values by denominator, not stale plotting. Evidence: reviews/20261129/plot_verification.json. No existing plot asset was changed.
- Added a buildable source/PDF mirror in final_article/, exact source diff and file/build hashes in reviews/20261129/overleaf_changes.diff and overleaf_edit_manifest.json. Updated current handoff and report review rules, and recorded user principles in AGENTS.md. Raw feedback/snapshots/rendered checks remain ignored.
- No new experiments, labels, checkpoints, predictions or dataset scores changed. Historical results_report/ source/PDF remains unchanged. No assignment submitted and no messages sent. Unrelated edits in HANDOVER.md, code/modal.py and code/to_yolo.py remain untouched.


## 2026-11-29 — Shareable answers and changes

- At Jakub's request, combined the six technical answers and implemented article changes in `final_article/REVIEW_FOR_JUAN.md`, with source/evidence links and the remaining overlay-interpretation/submission coordination.
- Rechecked that the final source,9-page PDF and plot hashes match the reviewed artifacts, and no confirmation flags remain. No article or numerical changes in this step. Linked the document from the article README and current handoff; private feedback remains local.

## 2026-11-29 — supporting values restored in the final article (Claude, finishing Codex's edit)

- Jakub approved adding back about six values from the main table so each Results paragraph has one or two supporting numbers (rubric; grader wrote "Results?" beside the depth-only sentence). Codex had applied them locally and on Overleaf before hitting its usage limit.
- Verified every value against `report_numbers.json`; changed "This also holds" to "The same holds", because the inserted ISOD clause made "This" ambiguous. Confirmed Overleaf matched Codex's local text before editing (no concurrent partner edits), applied the same phrase change there, and checked the live file is byte-identical to `final_article/results_section.tex`.
- Checks: local build 9 pages, no warnings; Overleaf recompile 9 pages, 0 errors, 0 warnings; rendered pages 5–7 inspected. Evidence: `reviews/20261129/supporting_values.diff`, `overleaf_changes.diff`, `overleaf_edit_manifest.json`.
