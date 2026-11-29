# Final article: answers to the six technical questions

Verified 29 November 2026 against saved predictions, labels, run metadata and source revision `4f9b2ece`. These are review notes, not changes to either article. The question numbers in parentheses match the red marks in Juan's draft 3.

**Implementation update:** the verified corrections have since been applied in the shared Overleaf copy. See `final_article/README.md` in the repository and `overleaf_changes.diff`. The initial review and its evidence below are preserved.

The downloaded draft is a useful basis for the final article: it states two research questions, explains the experiments before discussing them, and keeps the main argument independent of the appendices. Keep that structure. The corrections below do not require new training.

## 1. Evaluation area (Q4)

**Yes, the proposed rule is exactly the implemented rule.** For each recording, take one enclosing rectangle around all reference-object pixels across its five frames, expand it by 15 pixels on every side and clip it to the image. All five frames use that rectangle. For each of the four empty recordings, use one enclosing rectangle over object recordings with the same camera height and background, then expand it by 15 pixels. This is a single rectangle, including the space between objects; it is not a collection of separate object boxes.

The images passed to the models remain full images. Only scoring is restricted. This retains every annotated target but removes predictions outside the rectangle, including legitimate false alarms. It therefore measures performance around the placed objects, not whole-scene obstacle detection. The evaluation area is derived from test references and is not a region that a deployed robot would automatically know.

Source: [`code/make_gte_test_area.py`](https://github.com/KubaDusza/itr-low-lying-obstacles/blob/4f9b2ece/code/make_gte_test_area.py), introduced in `d3c1775c`; masks and manifest are under `results/gte_test_area_20261122/`. These were among 17 local commits missing from GitHub when Juan checked `44b157b4`. Those commits are now pushed on `results-report-revision`.

Independent reconstruction matched all 64 stored masks pixel for pixel. The floor-plane baseline gives pixel IoU **0.135882** and **62.428125** false regions/frame, reproducing 0.136 and 62.43.

## 2. Confidence intervals (Q6)

The current [`bootstrap_gte_contrasts.py`](https://github.com/KubaDusza/itr-low-lying-obstacles/blob/4f9b2ece/code/bootstrap_gte_contrasts.py) resamples the 64 recordings 10,000 times, with the same draws for both models. In each draw it sums counts over recordings **separately for each seed**, calculates each seed's score, and averages the three scores. It does **not** combine all three seeds' counts before dividing. This matches the estimator in the tables. The draft's bootstrap description comes from the older script and needs updating.

Seeds are not resampled. These intervals describe recording-sampling uncertainty conditional on the three trained runs. Report variation between seeds separately.

The original intervals are the 2.5th and 97.5th bootstrap percentiles. The submitted report's symmetric ± value was the **larger distance from the point estimate to either interval endpoint**, rounded for display. It is a conservative symmetric envelope, not a different bootstrap or standard error. For reference-trained RGB-D minus RGB:

| Metric | Difference | 95% interval | Published symmetric display |
|---|---:|---:|---:|
| Object-area pixel IoU | +0.052774 | +0.011879 to +0.088877 | +0.053 ± 0.041 |
| Object recall | +0.014249 | −0.019192 to +0.050063 | +0.014 ± 0.036 |

**Use the actual asymmetric intervals**, explicitly identified as 95% confidence intervals. For readability, put detailed intervals in a table and support each prose finding with only one or two values. The verification script reproduces every saved contrast and checks that all finite point estimates equal the corresponding table means.

## 3. RGB and RGB-D runs (Q8)

The report consistently uses `rgbd_reference210_s0–2` and `rgbd_sam210_s0–2`. These are the replacement RGB-D runs made with PyTorch 2.10; they are also the source models for the depth-input experiment. The older `esanet_full_rgbd_reference` set used the earlier runtime path and is not mixed into the reported averages. The 210 naming is about the software version, not a new model architecture or a different epoch budget.

The saved RGB and RGB-D argument files agree on the training settings apart from modality and dataset/output paths: ResNet-34 NBt1D, 640 × 448 inputs, 500 epochs, batch 8, SGD with learning rate 0.01, momentum 0.9, weight decay 0.0001 and median-frequency class weights. Both use the ESANet training pipeline; the Triton RGB-D wrapper calls the shared controller and dataset adapter. The paired reference/SAM RGB-D runs record identical source/data archive and depth-statistics hashes.

**They were not trained on identical hardware or a byte-identical environment.** RGB was trained on GTE; the replacement RGB-D metadata records Triton, PyTorch 2.10.0, CUDA 12.9 and an A100-SXM4-80GB. Contemporary run notes identify the RGB path as PyTorch 2.10 too, but the earlier RGB-D path as 2.14. Matching training arguments and PyTorch versions do not establish identical software builds or kernels. Do not say all hardware/environment conditions were identical. Also do not imply that two separately trained modality variants alone constitute a methodological flaw; the material caveats are environment differences and the extra RGB-D encoder/capacity.

The measured parameter counts are:

| ESANet version | Parameters |
|---|---:|
| RGB | 32,051,120 |
| D | 32,044,848 |
| RGB-D | 46,877,104 |

Thus **32.1M and 46.9M are correct**. They come from `code/profile_frozen_models.py` counting model parameters, with saved output in `results/frozen_v1/shire/model-profile.json`. An unchanged copy of that output is in [`evidence/rtx3090_model_profile.json`](evidence/rtx3090_model_profile.json). Its RTX 3090 timing experiment is distinct from the hardware used for training. Parameter counts do not depend on the timing hardware.

## 4. Full images versus the object area (Q9)

Include one explicit sensitivity result. We already know the ESANet mask-quality improvement reverses on full images; saying only that it *may* not hold is weaker than the evidence.

| Model | Full-image IoU, reference → SAM training labels | Object-area IoU, reference → SAM training labels |
|---|---:|---:|
| ESANet RGB | 0.486 → 0.469 | 0.521 → 0.598 |
| ESANet RGB-D | 0.554 → 0.498 | 0.573 → 0.632 |

These use the same predictions. Object recall is unchanged by the scoring rectangle. For RGB-D, full-image false regions increase from **2.84 to 6.03/frame**. Some detections may be real unannotated items, but the restricted region also removes real false alarms; neither fact supports a claim of improved whole-scene mask quality.

The defensible RQ2 finding is about recovering the annotated obstacles, with false detections and mask quality reported alongside it. The complete old full-image table is preserved at `44b157b4:results/results_report_20261122/report_numbers.json`; current object-area numbers are at the same path on `4f9b2ece`. No model was retrained for this comparison. A sentence or small row is enough; restoring a large appendix is unnecessary.

## 5. Depth-swap overlap, recall subset and figure (Q3)

The recorded permutations are identical across all three seeds. Pairings preserve camera height, background, nominal object distance and frame index, and change object set through a fixed cyclic ordering. The 20 empty frames keep their original depth. `code/triton_depth_ablation.py` defines this, and saved `permutation.json` files record what inference actually used.

**22% is reproducible with a specific denominator:** compute the fraction of target-object pixels overlapped by donor-object pixels separately in each nonempty frame, then average over the 300 frames. Using current instance IDs gives **22.163%**. Pooling all object pixels instead gives **9.716%**, so do not call 22% the fraction of all pooled object pixels.

The draft's zero-overlap recall uses older `OWN_manual/*_id.png` masks matched to current `objects.csv`. That matches 1,160 of 1,310 item/frame observations, of which 325 have zero overlap. Reproducing this selection gives 0.714872 with own depth and 0.731282 with swapped depth. The first value rounds directly to 0.71, not 0.72.

Use the **current canonical instance masks** (`results/gte_instance_proposals_20261121/manifest.json` and ID images) instead. All 1,310 item/frame areas match the scoring CSV. There are **395 zero-overlap item/frame observations**, representing 79 item/recording pairs. Across the three seeds, recall is:

| Depth input | Recall on the canonical zero-overlap subset |
|---|---:|
| Own depth | 0.589873 |
| Swapped depth | 0.601688 |
| No depth | 0.077637 |

This preserves the qualitative result: swapping depth does not lower average recall on this subset, while removing depth does. It does not show that object depth never matters. The crumpled white tissue on the poster is recovered in **8/15 observations with own depth and 0/15 with swapped depth**, confirming the specific counterexample in the draft.

The grader's word **“overlay” is ambiguous**. Do not present “overlap” as their confirmed meaning. A receiver/donor outline overlay would illustrate the pairing; the quantified overlap can accompany it if it helps the argument. It is optional supporting analysis, not a reason to launch more training.

The local cloth figure `results_report/figures/cloth_main.pdf` last changed at commit `c3736076` on **22 November, 21:40 CET**. It was not regenerated locally after that date. The generating function is `make_final_report_assets.cloth_main(seed=2)`. Its residual is fitted floor depth minus observed depth, shown in millimeters with ±50 mm color saturation. This is a camera-axis depth residual, **not the physical vertical height of an object**. The PDF-only review package cannot establish whether Juan subsequently regenerated his copy of the asset.

## 6. SAM checkpoint and floor dimming (Q5)

**Yes, the final ISOD reference proposals and the automatic-label experiment used the same checkpoint:**

```
bodhicitta/sam3
cba430d22f6fdc3f06ad3841274ec7bb55885f2f
```

The final proposal cache is `data/ISOD_sam_review/source-full-crayon/manifest.json`. Its `drivable_floor_rgb_scale` is **1.0**, so the final proposals **did not dim the floor**. An exploratory cache used 0.35, but that was not the final proposal source. A generic dimming note in the final manifest is misleading; the actual saved scale and code establish that the operation was inactive.

The distinction between the two workflows remains essential:

- **Reference creation:** SAM proposals plus original ISOD masks, floor-contact/region rules and saved human corrections. SAM ran on full images; original masks constrain the later reference-building steps.
- **Automatic-label experiment:** full RGB image plus the three agreed text prompts, followed by the fixed mask-union recipe. It does not read the original ISOD ground-truth mask. `data/ISOD_sam_all_v2/manifest.json` records the same model revision and “full RGB and text only.”

Prompt selection did use reviewed development images and validation feedback. Replace the conclusion's absolute “Without human annotation of the training images” with a claim about avoiding manual correction of **every training mask**. The draft should remain consistent with its own prompt-development description.

## Evidence and remaining article work

[`verification.json`](verification.json) contains exact values and input hashes. Run the independent, read-only checks in this complete local research workspace with:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-ml/bin/python reviews/20261129/verify_state.py
```

This reads local labels and saved scores, including research data not all stored in Git. It performs no model inference, training or network access and does not overwrite report assets. Third-party verification scripts from the review ZIP were read but not executed.

Before submission: update the bootstrap description; use canonical overlap-subset values (or omit that optional analysis); state the observed full-image reversal; resolve the checkpoint/runtime/area red marks; qualify the manual-annotation claim; check cloth names and figure numbering; remove all confirmation markers and compile the actual final sources. No article edits, external messages or submission were made during this review. Private instructor feedback and the downloaded review package remain local and ignored by Git.
