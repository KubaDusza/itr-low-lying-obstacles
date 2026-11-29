"""Read-only checks for the final-article technical questions. No model inference."""
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from triton_depth_ablation import permutation
import bootstrap_gte_contrasts as bootstrap


def gray(path):
    a = np.asarray(Image.open(path))
    return a[..., 0] if a.ndim == 3 else a


def read(path):
    return json.loads((ROOT / path).read_text())


manifest = read('results/gte_instance_proposals_20261121/manifest.json')['frames']
assert len(manifest) == 320
recordings = sorted({f['recording'] for f in manifest})
assert len(recordings) == 64
numbers = read('results/results_report_20261122/report_numbers.json')
result = dict(revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())

# Reconstruct the published evaluation boxes without changing their files.
bounds, shapes = {}, {}
for frame in manifest:
    rec, i = frame['recording'], frame['frame']
    mask = gray(ROOT / f'data/OWN_manual/{rec}_{i}.png') > 0
    shapes[rec] = mask.shape
    yy, xx = np.where(mask)
    if len(yy):
        b = [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())]
        old = bounds.get(rec, b)
        bounds[rec] = [min(old[0], b[0]), min(old[1], b[1]), max(old[2], b[2]), max(old[3], b[3])]
for rec in recordings:
    if rec in bounds:
        b = bounds[rec]
    else:
        setup = rec.split('_')[:2]
        peers = [v for k, v in bounds.items() if k.split('_')[:2] == setup]
        b = [min(v[0] for v in peers), min(v[1] for v in peers), max(v[2] for v in peers), max(v[3] for v in peers)]
    h, w = shapes[rec]
    x0, y0, x1, y1 = max(0, b[0]-15), max(0, b[1]-15), min(w, b[2]+16), min(h, b[3]+16)
    expected = np.zeros((h, w), bool); expected[y0:y1, x0:x1] = True
    actual = gray(ROOT / f'results/gte_test_area_20261122/{rec}.png') > 0
    assert np.array_equal(expected, actual), rec
result['area'] = dict(recordings_verified=64, object_recordings=60, empty_recordings=4,
                      rule='one enclosing box per recording over all five reference frames, plus15px; empty recordings use same-height/background enclosing box',
                      floor_plane=numbers['gte']['Floor plane'])

# Preserve the estimator: resample recordings jointly, score within each seed, average.
rec = bootstrap.per_recording(); names = sorted(rec['rgb_ref'])
draws = np.random.default_rng(20261122).integers(0, 64, size=(10_000, 64))
weights = np.stack([np.bincount(d, minlength=64) for d in draws])
boot, points = {}, {}
family = {'rgb':'ESANet RGB', 'rgbd':'ESANet RGB-D', 'd':'ESANet D', 'unet':'U-Net', 'seg':'YOLOv8n-seg', 'boxes':'YOLOv8n boxes'}
for arm in bootstrap.ARMS:
    x = np.stack([rec[arm][n] for n in names]); points[arm] = bootstrap.metrics(x.sum(0))
    boot[arm] = bootstrap.metrics((weights @ x.reshape(64, -1)).reshape(10_000, 3, 6))
    f, source = arm.rsplit('_', 1); key = family[f] + ' / ' + ('ref' if source == 'ref' else 'SAM')
    for metric, value in points[arm].items():
        if np.isfinite(value):
            assert abs(value - numbers['gte'][key][metric]['mean']) < 1e-12, (arm, metric)
contrasts = {}
for a, b in bootstrap.CONTRASTS:
    row = {}
    for metric in ('pixel_iou', 'object_recall', 'false_regions_per_frame'):
        if a.startswith('boxes') and metric == 'pixel_iou': continue
        delta = float(points[a][metric] - points[b][metric])
        lo, hi = map(float, np.percentile(boot[a][metric] - boot[b][metric], [2.5, 97.5]))
        row[metric] = dict(delta=delta, ci95=[lo, hi], conservative_symmetric_half_width=max(delta-lo, hi-delta))
        saved = numbers['bootstrap'][f'{a} - {b}'][metric]
        assert abs(delta-saved['delta']) < 1e-12 and np.allclose([lo,hi], saved['ci95'], atol=1e-12)
    contrasts[f'{a} - {b}'] = row
result['confidence_intervals'] = contrasts

# Use actual inference pairing and canonical item/group masks, not older _id files.
saved_pair = read('results/triton_20261121/production/depth_ablations/rgbd_reference210_s0/permutation.json')
for seed in (1, 2):
    assert saved_pair == read(f'results/triton_20261121/production/depth_ablations/rgbd_reference210_s{seed}/permutation.json')
assert saved_pair == permutation(sorted(saved_pair))
foreground, canonical = {}, {}
for frame in manifest:
    ids = gray(ROOT / 'results/gte_instance_proposals_20261121' / frame['path']).copy()
    for attr in frame['objects']:
        if attr['unit'] == 'uncertain_reference_fragment': ids[ids == attr['id']] = 0
        else:
            canonical[frame['recording'], str(frame['frame']), str(attr['id'])] = int((ids == attr['id']).sum())
    foreground[f"{frame['recording']}_{frame['frame']}"] = ids > 0
frame_rates, overlap_counts, target_counts, zero_overlap = [], [], [], set()
for frame in manifest:
    name = f"{frame['recording']}_{frame['frame']}"; target = foreground[name]; donor = foreground[saved_pair[name]]
    if target.any():
        common = int((target & donor).sum()); total = int(target.sum())
        frame_rates.append(common / total); overlap_counts.append(common); target_counts.append(total)
    ids = gray(ROOT / 'results/gte_instance_proposals_20261121' / frame['path'])
    for attr in frame['objects']:
        if attr['unit'] == 'uncertain_reference_fragment': continue
        region = ids == attr['id']
        if not (region & donor).any(): zero_overlap.add((frame['recording'], str(frame['frame']), str(attr['id'])))
observations = list(csv.DictReader((ROOT / 'results/results_report_20261122/revision/objects.csv').open()))
baseline = [r for r in observations if r['model'] == 'rgbd_reference210_s0__normal']
assert len(canonical) == len(baseline) == 1310
assert all(canonical[r['recording'], r['frame'], r['id']] == int(r['area_pixels']) for r in baseline)
zero_results = {}
for variant in ['normal', 'permuted_depth', 'missing_raw_depth']:
    per_seed = []
    for seed in range(3):
        selected = [r for r in observations if r['model'] == f'rgbd_reference210_s{seed}__{variant}' and
                    (r['recording'], r['frame'], r['id']) in zero_overlap]
        assert len(selected) == len(zero_overlap)
        per_seed.append(float(np.mean([float(r['coverage']) >= .5 for r in selected])))
    zero_results[variant] = dict(mean=float(np.mean(per_seed)), per_seed=per_seed)
result['donor_overlap'] = dict(frame_mean_fraction=float(np.mean(frame_rates)), pooled_pixel_fraction=sum(overlap_counts)/sum(target_counts),
                               nonempty_frames=len(frame_rates), canonical_object_frame_observations=1310,
                               zero_overlap_observations=len(zero_overlap), recall=zero_results,
                               changed_empty_frames=sum(k != v for k,v in saved_pair.items() if '_empty_' in k))

# Reproduce the partner's legacy-ID subset to explain the different denominator.
import cv2
cv2.setNumThreads(1)
legacy = {name: cv2.imread(str(ROOT / f'data/OWN_manual/{name}_id.png'), 0) for name in saved_pair}
old_area, old_overlap = {}, {}
for name, ids in legacy.items():
    donor = legacy[saved_pair[name]] > 0
    for ident in np.unique(ids):
        if not ident: continue
        key = (*name.rsplit('_', 1), str(int(ident))); region = ids == ident
        old_area[key] = int(region.sum()); old_overlap[key] = float((region & donor).sum() / region.sum())
base = {(r['recording'], r['frame'], r['id']): r for r in observations if r['model'] == 'rgbd_reference210_s0__normal'}
matched = {k for k, r in base.items() if k in old_area and old_area[k] == int(r['area_pixels'])}
legacy_zero = {k for k in matched if old_overlap[k] == 0}
legacy_recall = {}
for variant in ['normal', 'permuted_depth']:
    selected = [r for r in observations if r['model'] in [f'rgbd_reference210_s{s}__{variant}' for s in range(3)] and
                (r['recording'], r['frame'], r['id']) in legacy_zero]
    legacy_recall[variant] = float(np.mean([float(r['coverage']) >= .5 for r in selected]))
result['legacy_overlap_subset'] = dict(matched_observations=len(matched), zero_overlap_observations=len(legacy_zero), recall=legacy_recall)
assert len(matched) == 1160 and len(legacy_zero) == 325 and len(zero_overlap) == 395
result['cloth_tissue'] = {}
for variant in ['normal', 'permuted_depth']:
    selected = [r for r in observations if r['model'] in [f'rgbd_reference210_s{s}__{variant}' for s in range(3)] and
                r['recording'] == 'h52_poster_rags_075' and r['id'] == '2']
    assert len(selected) == 15
    result['cloth_tissue'][variant] = dict(observations=len(selected), detected=sum(float(r['coverage']) >= .5 for r in selected))

# Saved full-frame results and current object-area results use the same runs.
old = json.loads(subprocess.check_output(['git','show','44b157b4:results/results_report_20261122/report_numbers.json'],cwd=ROOT))
result['full_frame_vs_area'] = {}
for key in ['ESANet RGB / ref','ESANet RGB / SAM','ESANet RGB-D / ref','ESANet RGB-D / SAM']:
    for metric in ['object_recall']:
        assert old['gte'][key][metric] == numbers['gte'][key][metric]
    result['full_frame_vs_area'][key] = dict(full_frame=old['gte'][key], object_area=numbers['gte'][key])

# Cache manifests settle checkpoint identity and whether floor dimming was active.
proposal = read('data/ISOD_sam_review/source-full-crayon/manifest.json')
automatic = read('data/ISOD_sam_all_v2/manifest.json')['cache_provenance']
assert proposal['model'] == automatic['model'] and proposal['revision'] == automatic['revision']
result['sam'] = dict(model=proposal['model'], revision=proposal['revision'],
                     final_proposal_floor_rgb_scale=proposal['source_mask']['drivable_floor_rgb_scale'],
                     final_auto_input=automatic['input'], exploratory_dimmed_cache_exists=(ROOT/'data/ISOD_sam_review/source-scale-0.35/manifest.json').exists())
result['profile'] = read('results/frozen_v1/shire/model-profile.json')
rgb_args_paths = list((ROOT / 'results/frozen_v1/glaurung/runs/esanet_full_rgb_reference_s0').glob('isod/checkpoints_*/args.json'))
rgbd_args_paths = list((ROOT / 'results/triton_20261121/production/runs/rgbd_reference210_s0').glob('history/isod/checkpoints_*/args.json'))
assert len(rgb_args_paths) == len(rgbd_args_paths) == 1
rgb_args, rgbd_args = [json.loads(paths[0].read_text()) for paths in (rgb_args_paths, rgbd_args_paths)]
argument_differences = {k: [rgb_args.get(k), rgbd_args.get(k)] for k in rgb_args.keys() | rgbd_args.keys()
                        if rgb_args.get(k) != rgbd_args.get(k)}
assert set(argument_differences) <= {'modality', 'dataset_dir', 'results_dir'}
runtimes = {f'{source}_s{s}': read(f'results/triton_20261121/production/runs/rgbd_{source}210_s{s}/runtime.json')
            for source in ['reference', 'sam'] for s in range(3)}
assert all(v['input_archives'] == runtimes['reference_s0']['input_archives'] for v in runtimes.values())
result['training_comparison'] = dict(argument_files=[str(paths[0].relative_to(ROOT)) for paths in (rgb_args_paths, rgbd_args_paths)],
                                    differences=argument_differences, rgbd_runtimes=runtimes)
evidence = ['code/make_gte_test_area.py', 'code/bootstrap_gte_contrasts.py',
            'results/results_report_20261122/report_numbers.json',
            'results/results_report_20261122/revision/objects.csv',
            'results/gte_instance_proposals_20261121/manifest.json',
            'data/ISOD_sam_review/source-full-crayon/manifest.json',
            'data/ISOD_sam_all_v2/manifest.json',
            'results/frozen_v1/shire/model-profile.json']
result['evidence_sha256'] = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in evidence}

(OUT / 'verification.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
print(json.dumps(dict(area=result['area']['recordings_verified'], ci_rgbd_rgb=contrasts['rgbd_ref - rgb_ref'],
                     donor_overlap=result['donor_overlap'], sam=result['sam']), indent=2))
