# Final article: answers and changes

29 November 2026. These answers refer to the corrected [shared Overleaf copy](https://www.overleaf.com/project/6b056e484eb87151d490b4a5), mirrored in this directory. The article revision is **b249d470**. Its [PDF](REPORT.pdf) has **9 pages**, including two appendix pages, and compiled on Overleaf with **zero errors and zero warnings**. No final assignment has been submitted.

The draft's structure, existing tables, plots and qualitative examples are retained. The verified issues are corrected; no additional training is needed for them.

## Answers to your questions

### 1. GTE-Floor evaluation box — Q4 in the draft

Yes, your reconstruction is correct: one enclosing box around all reference objects across a recording's five frames, expanded by 15 pixels and clipped to the image. Each empty recording uses one enclosing box over the objects in recordings with the same camera height and background, with the same margin.

Inputs remain full images; only scoring is restricted. This also ignores real false alarms outside the box, so these are object-area results. The description now makes that explicit.

The [implementation](../code/make_gte_test_area.py) and [64 masks/manifest](../results/gte_test_area_20261122/manifest.json) were in local commits that had not been pushed when you checked `44b157b4`. They are now published. All 64 masks were independently reconstructed exactly. The floor-plane results reproduce **IoU 0.136 and 62.43 false regions/frame**.

### 2. Confidence intervals — Q6

The symmetric ± values used the **larger distance from the estimate to either endpoint** of the percentile interval. They were conservative symmetric envelopes, not a different statistical test.

The article now gives the actual asymmetric percentile intervals in a labelled appendix table. For reference-trained RGB-D minus RGB, object-area IoU changes by **+0.053**, with a **95% interval from +0.012 to +0.089**. Object recall changes by **+0.014**, with a **95% interval from −0.019 to +0.050**.

The current [bootstrap script](../code/bootstrap_gte_contrasts.py) resamples 64 recordings jointly for both models, 10,000 times. It sums counts **separately for each seed**, calculates each seed's score, then averages the three scores. The draft described the older calculation that pooled counts across seeds; that is corrected. Seeds are not resampled, so the intervals describe recording sampling; seed variation is reported separately. Statistical callouts such as “excludes zero” were removed from the main results.

### 3. RGB versus RGB-D runs — Q8

The report consistently uses **`rgbd_reference210_s0–2`** and the paired **`rgbd_sam210_s0–2`** replacement runs, including the depth-input tests. These use PyTorch 2.10; the older RGB-D cohort used the earlier 2.14 runtime path and is not mixed into the reported averages.

Saved training arguments match the RGB configuration apart from modality and dataset/output paths: the same ESANet configuration, input size, optimizer settings, batch size and 500-epoch schedule. However, RGB/D were trained on GTE and the replacement RGB-D runs on Triton; hardware and software builds were not identical. The methodology now states the matched settings and the remaining differences.

The measured parameter counts are **32,051,120 for RGB**, **32,044,848 for D**, and **46,877,104 for RGB-D**. Thus 32.1M/46.9M are correct; see the saved [profiling output](../reviews/20261129/evidence/rtx3090_model_profile.json). The extra RGB-D encoder means this is not an equal-capacity input-only comparison.

### 4. Full images — Q9

The article now reports the observed difference explicitly. With reference → SAM training labels, ESANet RGB-D IoU changes from **0.573 → 0.632 inside the object area**, but **0.554 → 0.498 on full images**. RGB also improves inside the area and declines on full images. These are the same saved predictions, scored on different areas.

Object recall is unchanged by the scoring box. The abstract, results and conclusion therefore distinguish better recovery of annotated obstacles from better whole-image masks, rather than saying the improvement merely *might* fail to generalize.

### 5. Depth swap, overlap and Fig. 5 — Q3

The saved pairings preserve camera height, background, nominal distance and frame index, and change the object set through a fixed cyclic order. They are the same across seeds; the 20 empty frames keep their own depth.

**22% is correct as the mean per-frame overlap over the 300 nonempty frames.** Pooling all object pixels instead gives 9.72%, so the denominator matters and is now stated.

The 0.72/0.73 calculation used older instance-ID masks and a smaller matched subset. Current canonical masks match all **1,310 object/frame observations** in the scoring CSV. Their zero-overlap subset contains **395 observations** (79 object/recording pairs): recall is **0.590 with own depth and 0.602 with swapped depth**. These values replace the older subset results in the appendix. The tissue example is confirmed: **8/15 detections with own depth, 0/15 with swapped depth**.

The depth graph uses **all objects**, not that subset. Its exact means are **0.642748 own depth, 0.641221 swapped depth, 0.077608 no depth**, correctly displayed as **0.64/0.64/0.08**. The depth/scatter and distance/size plots were reproduced from current saved metrics; their text and vector graphics match the article's assets exactly. See [plot verification](../reviews/20261129/plot_verification.json).

The local cloth figure last changed on **22 November at 21:40 CET**, in `c3736076`. The figure in the shared draft matches that asset; it was retained. Its residual is fitted floor depth minus measured depth along the camera axis, in millimeters, not physical object height.

The instructor's word **“overlay” remains ambiguous**. We have verified and described overlap; we have not established whether a separate donor/receiver overlay illustration was intended.

### 6. SAM 3 checkpoint and floor dimming — Q5

Both final ISOD reference proposals and automatic labels used **`bodhicitta/sam3`**, revision **`cba430d22f6fdc3f06ad3841274ec7bb55885f2f`**. The final proposal cache has floor scale **1.0: no dimming**. Scale 0.35 was exploratory. Checkpoint and no-dimming details are now in the appendix.

Reference creation uses original ISOD masks, rules and human corrections after SAM proposals. The automatic-label experiment uses **full RGB plus the three prompts**, with no original ISOD mask input. Prompt selection did use reviewed development data, so the conclusion now describes avoiding manual correction of every training mask, rather than claiming no human annotation at all.

## Changes applied to the article

- Resolved all eight red confirmation marks and removed the confirmation macro.
- Corrected the evaluation-box rule, empty-recording handling and full-image-input description.
- Corrected the bootstrap estimator and replaced symmetric ± values with labelled percentile intervals in an appendix table.
- Clarified the RGB/RGB-D settings, hardware/environment differences and parameter counts.
- Replaced the legacy depth-swap subset values and specified the overlap denominator.
- Stated the known full-image IoU reversal in the abstract, results and conclusion.
- Qualified the manual-annotation claim and confirmed SAM checkpoint/no dimming.
- Cut repeated table-score lists and redundant run inventory; results now emphasize findings and tradeoffs. Removed interval-includes/excludes-zero callouts from the main results.
- Wrote the research questions out in the conclusion instead of RQ1/RQ2 labels.
- Removed the spare references page through text reductions. Main text and references occupy pages 1–7; appendices occupy 8–9. Fonts, margins, existing tables and figures were retained.

Only **REPORT.tex, results_section.tex and appendix.tex** changed from the downloaded source; all **22 other original files/assets** are byte-identical. No models were retrained and no existing predictions or dataset scores changed. The old submitted results report remains untouched.

## Checks and handoff

The current source, PDF and plot hashes match the checked artifacts. All nine pages were rendered and reviewed. There are no remaining red flags or undefined-reference warnings. The single underfull bibliography-line info message is not a compile error.

The remaining coordination is to review this corrected copy together and agree who submits it. The final article has not been submitted. The only unresolved feedback interpretation is the meaning of “overlay,” noted above.

For the exact edits, see the [source diff](../reviews/20261129/overleaf_changes.diff). For detailed calculations and provenance, see the [technical answers](../reviews/20261129/TECHNICAL_ANSWERS.md), [verification results](../reviews/20261129/verification.json), and [edit/build manifest](../reviews/20261129/overleaf_edit_manifest.json).

## Update, 29 November

A few supporting numbers are back in the Results, one or two per paragraph, as the rubric asks: depth-only versus RGB recall (0.388 and 0.383 against 0.854 and 0.628), RGB-D versus RGB recall on GTE-Floor (0.643 against 0.628), GTE-Floor IoU 0.573 against 0.521 with seed standard deviations 0.090 and 0.084, SAM 3's GTE-Floor recall of 0.945, and the box detector's recall of 0.675 against an IoU of 0.237. The long lists and the confidence-interval callouts stay out of the main text.
