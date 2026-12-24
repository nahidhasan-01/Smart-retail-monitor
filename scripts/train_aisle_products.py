"""Reproducible first experiment; separate video groups, aisle ROI only."""
import json
import argparse
from pathlib import Path
import torch
from products import ROOT, validate
from ultralytics import YOLO

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--name', default='aisle_products_960')
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/retail/aisle_products_pilot')
    parser.add_argument('--model', type=Path, default=ROOT/'yolo11n.pt')
    parser.add_argument('--freeze', type=int, default=0)
    parser.add_argument('--lr0', type=float, default=0.001)
    args = parser.parse_args()
    if args.epochs <= 0 or args.imgsz <= 0 or args.freeze < 0 or not 0 < args.lr0 < 1:
        parser.error('Invalid epochs, image size, freeze count or learning rate')
    dataset = args.dataset.resolve()
    print(json.dumps(validate(dataset), indent=2), flush=True)
    torch.set_num_threads(4)
    model = YOLO(str(args.model.resolve()))
    model.train(data=str(dataset / 'data.yaml'), epochs=args.epochs, patience=0,
                device='cpu', imgsz=args.imgsz, batch=4, workers=0, seed=42,
                deterministic=True, optimizer='AdamW', lr0=args.lr0, freeze=args.freeze,
                mosaic=0.5, close_mosaic=10, degrees=10, translate=0.1,
                scale=0.25, fliplr=0.5, flipud=0.0, cache=False,
                project=str(ROOT/'outputs/training'), name=args.name,
                plots=True)
    print(f'Finished training: {model.trainer.save_dir}', flush=True)
