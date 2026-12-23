"""YOLO11 / YOLOv8 controlled NEU-DET experiments."""
import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def completed_run(name, settings):
    import yaml

    for folder in sorted((ROOT / 'runs').glob(name + '*')):
        suffix = folder.name[len(name):]
        if suffix and not suffix.isdigit():
            continue
        try:
            config = yaml.safe_load((folder / 'args.yaml').read_text(encoding='utf-8'))
            if not isinstance(config, dict) or any(config.get(k) != v for k, v in settings.items()):
                continue
            with (folder / 'results.csv').open(newline='') as f:
                epochs = [int(row['epoch']) for row in csv.DictReader(f)]
            if epochs == list(range(1, settings['epochs'] + 1)) and (folder / 'weights/best.pt').stat().st_size:
                return folder
        except (OSError, ValueError, KeyError, TypeError, csv.Error, yaml.YAMLError):
            continue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['smoke', 'train', 'compare', 'test'])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default='0')
    parser.add_argument('--skip-completed', action='store_true', help='Reuse matching completed compare runs')
    parser.add_argument('--weights', type=Path, help='Selected best.pt for final test')
    args = parser.parse_args()
    if args.action == 'test' and not (args.weights and args.weights.is_file()):
        parser.error('test requires --weights pointing to a trained best.pt')
    if args.weights:
        args.weights = args.weights.resolve()
    os.chdir(ROOT)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT))
    print('Loading PyTorch...', flush=True)
    import torch
    print('Loading torchvision and math libraries. Please wait...', flush=True)
    import torchvision
    print('torchvision', torchvision.__version__, flush=True)
    import ultralytics
    from ultralytics import YOLO

    print('Ultralytics', ultralytics.__version__, ultralytics.__file__)
    print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda)
    if args.device != 'cpu':
        if not torch.cuda.is_available():
            raise SystemExit('CUDA unavailable. Check PyTorch and NVIDIA driver.')
        print(torch.cuda.get_device_name(int(args.device)))
    common = dict(data=str(ROOT / 'data.yaml'), imgsz=640, batch=args.batch,
                  device=args.device, workers=0, project=str(ROOT / 'runs'))
    if args.action == 'test':
        metrics = YOLO(str(args.weights)).val(split='test', name='final_test', **common)
        report = dict(weights=str(args.weights), precision=float(metrics.box.mp),
                      recall=float(metrics.box.mr), map50=float(metrics.box.map50),
                      map50_95=float(metrics.box.map))
        (Path(metrics.save_dir) / 'test.json').write_text(json.dumps(report, indent=2))
        print(report)
        return

    experiments = [('yolo11n', 0.01)]
    if args.action == 'compare':
        experiments += [('yolo11n', 0.1), ('yolo11n', 0.001), ('yolov8n', 0.01)]
    smoke = args.action == 'smoke'
    for i, (model, lr) in enumerate(experiments, 1):
        name = 'smoke' if smoke else f'{model}_sgd_{lr}_{args.epochs}ep'
        options = dict(**common, epochs=1 if smoke else args.epochs,
                       optimizer='SGD', lr0=lr, seed=42, deterministic=True,
                       patience=0, warmup_epochs=0 if smoke else 3, close_mosaic=0 if smoke else 10)
        print(f'[{i}/{len(experiments)}] {name}', flush=True)
        if args.action == 'compare' and args.skip_completed:
            done = completed_run(name, dict(model=model + '.pt', **options))
            if done:
                print('Skipping completed run:', done, flush=True)
                continue
        net = YOLO(model + '.pt')
        net.train(**options, name=name)
        print('Validation results:', net.trainer.save_dir / 'results.csv')
        print('Best weights:', net.trainer.best)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit('Interrupted. Use compare --skip-completed to skip finished experiments.')
