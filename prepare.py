"""Build a reproducible NEU-DET split without modifying original files."""
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'NEU-DET-with-yolov8/data/NEU-DET'
OUT = ROOT / 'dataset'
NAMES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']


def main():
    rng = random.Random(42)
    hashes = defaultdict(list)
    boxes = {}
    events = []
    for subset in ('train', 'test'):
        files = sorted((SOURCE / subset / 'images').glob('*.jpg'))
        labels = SOURCE / subset / 'labels'
        assert {p.stem for p in files} == {p.stem for p in labels.glob('*.txt')}
        for p in files:
            with Image.open(p) as im:
                assert im.size == (200, 200), p
                digest = hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
            hashes[digest].append(p)
            rows = {}
            for line in (labels / (p.stem + '.txt')).read_text().splitlines():
                c, x, y, w, h = map(float, line.split())
                assert c in range(6) and 0 < w <= 1 and 0 < h <= 1, p
                assert w/2-1e-6 <= x <= 1-w/2+1e-6 and h/2-1e-6 <= y <= 1-h/2+1e-6, p
                key = (int(c), x, y, w, h)
                if key in rows:
                    events.append(['duplicate_box', p.name, line])
                rows[key] = line
            assert rows, p
            boxes[p] = rows

    duplicate = set()
    for group in hashes.values():
        if len(group) > 1:
            duplicate.update(group)
            events.append(['same_pixels', group[0].name, ','.join(p.name for p in group[1:])])
    split = {p: p.parents[1].name for p in boxes}
    for name in NAMES:
        pool = [p for p in boxes if split[p] == 'train' and p not in duplicate
                and p.stem.rsplit('_', 1)[0] == name]
        for p in rng.sample(pool, 30):
            split[p] = 'val'
    for group in hashes.values():
        assert len({split[p] for p in group}) == 1, group
    for s, n in [('train', 240), ('val', 30), ('test', 30)]:
        counts = Counter(p.stem.rsplit('_', 1)[0] for p in boxes if split[p] == s)
        assert counts == Counter({k: n for k in NAMES}), counts
        for folder in ('images', 'labels'):
            dest = OUT / folder / s
            dest.mkdir(parents=True, exist_ok=True)
            extra = {f.stem for f in dest.iterdir()} - {p.stem for p in boxes if split[p] == s}
            if extra:
                raise ValueError(f'Unexpected files in {dest}: {extra}')
        print(s, sum(counts.values()), 'images,', sum(len(boxes[p]) for p in boxes if split[p] == s), 'boxes')

    with (ROOT / 'split.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source', 'split', 'boxes', 'rgb_sha256'])
        for digest, group in hashes.items():
            for p in group:
                s = split[p]
                shutil.copyfile(p, OUT / 'images' / s / p.name)
                (OUT / 'labels' / s / (p.stem + '.txt')).write_text(
                    '\n'.join(boxes[p].values()) + '\n')
                writer.writerow([p.relative_to(SOURCE).as_posix(), s, len(boxes[p]), digest])
    with (ROOT / 'audit.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['issue', 'image', 'detail'])
        writer.writerows(events)
    config = dict(path=OUT.as_posix(), train='images/train', val='images/val',
                  test='images/test', nc=6, names=NAMES)
    (ROOT / 'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    sample = [next(p for p in boxes if split[p] == 'train' and p.stem.startswith(n+'_')) for n in NAMES]
    sample += sorted(duplicate)
    sheet = Image.new('RGB', (832, 232*((len(sample)+3)//4)), '#162338')
    draw = ImageDraw.Draw(sheet)
    for i, p in enumerate(sample):
        a, b = 4+i%4*208, 4+i//4*232
        with Image.open(p) as im:
            sheet.paste(im.convert('RGB'), (a,b))
        for c,x,y,w,h in boxes[p]:
            draw.rectangle((a+200*(x-w/2), b+200*(y-h/2), a+200*(x+w/2), b+200*(y+h/2)),
                           outline='#4fffd0', width=2)
        draw.text((a+2,b+204), p.stem, fill='white')
    sheet.save(ROOT / 'preview.png')
    print(len(hashes), 'unique images', events)


if __name__ == '__main__':
    main()
