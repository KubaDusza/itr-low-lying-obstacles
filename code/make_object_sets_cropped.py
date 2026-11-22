"""Object-set gallery for the results report, cropped to the band of floor holding the objects
(methodology-review comment: crop the photographs horizontally). The tape measure stays in view."""
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'figures/dataset'
OUT = ROOT / 'results_report/figures/object_sets.png'
# (file, label, top, bottom) as fractions of the oriented photo height
PANELS = [('1_cables.jpg', '(a) Cables', .18, .74), ('2_tapes.jpg', '(b) Tape rolls', .22, .62),
          ('3_hexkeys.jpg', '(c) Hex keys and square', .14, .66), ('4_random.jpg', '(d) Mixed small items', .13, .66),
          ('5_screws.jpg', '(e) Screws and bolts', .14, .62), ('6_chess.jpg', '(f) Chess pieces', .14, .66),
          ('7_rags.jpg', '(g) Cloths and tissues', .10, .76)]
W, H, GAP, LAB = 1000, 420, 40, 70
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Times New Roman.ttf', 46)
tiles = []
for name, label, t, b in PANELS:
    im = ImageOps.exif_transpose(Image.open(SRC / name)).convert('RGB')
    im = im.crop((0, round(t * im.height), im.width, round(b * im.height)))
    s = min(W / im.width, H / im.height)
    tiles.append((im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.LANCZOS), label))
rows = [tiles[0:3], tiles[3:5], tiles[5:7]]
sheet = Image.new('RGB', (3 * W + 2 * GAP, 3 * (H + LAB) + 2 * GAP), 'white'); d = ImageDraw.Draw(sheet)
for r, row in enumerate(rows):
    x0 = (sheet.width - (len(row) * W + (len(row) - 1) * GAP)) // 2
    for k, (im, label) in enumerate(row):
        x = x0 + k * (W + GAP); y = r * (H + LAB + GAP)
        sheet.paste(im, (x + (W - im.width) // 2, y + (H - im.height) // 2))
        tw = d.textlength(label, font=font); d.text((x + (W - tw) / 2, y + H + 10), label, font=font, fill='black')
sheet.save(OUT, dpi=(300, 300)); print(OUT, sheet.size)
