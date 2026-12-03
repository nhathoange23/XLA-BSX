"""Nạp model YOLO của dự án và dự đoán khung biển số."""

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / 'models' / 'yolo'


def load_detector(model_dir=DEFAULT_MODEL_DIR):
    config_home = ROOT / 'outputs' / 'ultralytics_config'
    config_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(config_home))
    import torchvision  # Load native operators before OpenCV on Windows.
    from ultralytics import YOLO

    model_dir = Path(model_dir)
    config = json.loads((model_dir / 'config.json').read_text(encoding='utf-8'))
    weights = model_dir / config['weights']
    if not weights.is_file():
        raise FileNotFoundError(weights)
    return YOLO(str(weights)), config


def predict_frame(frame, model, config):
    return model.predict(
        frame, device='cpu', imgsz=config['imgsz'], conf=config['threshold'],
        iou=config['iou_nms'], max_det=config['max_det'], verbose=False,
    )[0]
