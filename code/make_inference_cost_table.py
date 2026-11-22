"""Compact CPU comparison and separately labeled saved GTE GPU timings."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/extended_training_20261122/cost'
OUT = ROOT / 'results_report'
cpu = json.loads((BASE / 'cpu.json').read_text())
assert cpu['complete'] and (BASE / 'cpu.VERIFIED').exists()
profile = json.loads((ROOT / 'results/frozen_v1/shire/model-profile.json').read_text())
assert profile['gpu'] == 'NVIDIA GeForce RTX 3090'
assert profile['dtype'] == 'float32' and profile['batch'] == 1

lines = [r'\begin{table}[H]', r'\caption{CPU and GPU latency (ms).}\label{tab:inference-cost}',
         r'\centering\footnotesize', r'\setlength{\tabcolsep}{4pt}',
         r'\begin{minipage}[t]{.47\textwidth}\centering',
         r'\begin{tabular}{lr}\toprule',
         r'\multicolumn{2}{c}{Xeon Gold 6230, 8 threads}\\',
         r'Pipeline & End-to-end\\\midrule']
rows = [next(r for r in cpu['rows'] if r['model'].startswith(prefix)) for prefix in ['YOLO', 'SAM']]
for name, row in zip(['YOLOv8n boxes', 'SAM 3, three prompts'], rows):
    value = f"{row['median_ms']:.2f}"
    if row['median_ms'] == min(r['median_ms'] for r in rows):
        value = r'\textbf{' + value + '}'
    lines.append(name + ' & ' + value + r'\\')
lines += [r'\bottomrule\end{tabular}\end{minipage}\hfill',
          r'\begin{minipage}[t]{.47\textwidth}\centering',
          r'\begin{tabular}{lr}\toprule',
          r'\multicolumn{2}{c}{GeForce RTX 3090}\\',
          r'Model & Forward only\\\midrule']
names = [('esanet_rgb', 'ESANet RGB'), ('esanet_depth', 'ESANet D'), ('esanet_rgbd', 'ESANet RGB-D'),
         ('unet_rgb', 'U-Net'), ('yolov8n_seg_rgb', 'YOLOv8n-seg')]
best = min(profile['models'][key]['forward_median_ms'] for key, _ in names)
for key, label in names:
    value = profile['models'][key]['forward_median_ms']
    cell = f'{value:.2f}'
    if value == best:
        cell = r'\textbf{' + cell + '}'
    lines.append(label + ' & ' + cell + r'\\')
lines += [r'\bottomrule\end{tabular}\end{minipage}', r'\end{table}']
(OUT / 'inference_cost_table.tex').write_text('\n'.join(lines) + '\n')
print('CPU comparison and saved RTX 3090 model timings written.')
