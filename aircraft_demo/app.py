import base64
import sys
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.ops import nms
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pill.ml.crop import crop_pill
from pill.ml.models import build_model as build_pill_model

CHECKPOINT = ROOT / 'runs/detect/aircraft_defect_yolo/yolov8n_experiment-3/weights/best.pt'
# The validation split favors 0.15 over 0.25 for defect recall, with
# the same number of false positives on its four unannotated images.
AIRCRAFT_THRESHOLD = 0.15
AIRCRAFT_TILE_THRESHOLD = 0.28
PILL_THRESHOLD = 0.50
PILL_CLASSES = ('good', 'color', 'combined', 'contamination', 'crack', 'faulty_imprint', 'pill_type', 'scratch')
# Keep local inference available when the GPU driver loses its CUDA context.
DEVICE = 'cpu'
torch.set_num_threads(min(4, torch.get_num_threads()))
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 12 * 1024 * 1024
inference_lock = Lock()


@lru_cache(maxsize=1)
def detector():
    return YOLO(str(CHECKPOINT))


@lru_cache(maxsize=1)
def pill_classifier():
    model = build_pill_model('resnet50', len(PILL_CLASSES), pretrained=False)
    checkpoint = ROOT / 'pill/saved_models/resnet50_fold0.pt'
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return model.to(DEVICE).eval().requires_grad_(False)


def inspect_aircraft(image):
    result = detector().predict(image, device=DEVICE, imgsz=640, conf=AIRCRAFT_THRESHOLD,
                                max_det=20, verbose=False)[0]
    if len(result.boxes):
        return [{'bounds': bounds, 'label': result.names[int(class_id)]}
                for bounds, class_id in zip(result.boxes.xyxyn.cpu().tolist(),
                                            result.boxes.cls.cpu().tolist())]

    # A second pass gives small marks more pixels at the detector input size.
    width, height = image.size
    tile_width, tile_height = 2 * width // 3, 2 * height // 3
    if min(tile_width, tile_height) < 32:
        return []
    origins = [(x, y) for y in (0, height - tile_height) for x in (0, width - tile_width)]
    tiles = [image.crop((x, y, x + tile_width, y + tile_height)) for x, y in origins]
    results = detector().predict(tiles, device=DEVICE, imgsz=640, conf=AIRCRAFT_TILE_THRESHOLD,
                                 max_det=20, verbose=False)
    boxes, scores, labels = [], [], []
    for (x, y), tile in zip(origins, results):
        boxes.extend([left + x, top + y, right + x, bottom + y]
                     for left, top, right, bottom in tile.boxes.xyxy.cpu().tolist())
        scores.extend(tile.boxes.conf.cpu().tolist())
        labels.extend(tile.names[int(class_id)] for class_id in tile.boxes.cls.cpu().tolist())
    if not boxes:
        return []
    coordinates = torch.tensor(boxes)
    selected = nms(coordinates, torch.tensor(scores), 0.45)[:20]
    bounds = (coordinates[selected] / coordinates.new_tensor([width, height, width, height])).tolist()
    return [{'bounds': region, 'label': labels[index]} for region, index in zip(bounds, selected.tolist())]


@torch.enable_grad()
def inspect_pill(image):
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    resized, crop, _ = crop_pill(bgr, 224)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    batch = torch.from_numpy(rgb).to(DEVICE).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    mean = batch.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = batch.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    model = pill_classifier()
    features = []
    hook = model.backbones[0].layer4.register_forward_hook(
        lambda module, inputs, output: features.append(output)
    )
    try:
        logits = model(((batch - mean) / std).contiguous().requires_grad_())[0]
    finally:
        hook.remove()

    # The checkpoint's first class is good. Combine the other seven
    # class probabilities into a single defect probability.
    defect_log_odds = logits[1:].logsumexp(dim=0) - logits[0]
    defect = defect_log_odds.detach().sigmoid().item() >= PILL_THRESHOLD
    preview = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    highlighted = False
    if defect:
        activation = features[0]
        gradients, = torch.autograd.grad(defect_log_odds, activation)
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = (weights * activation).sum(dim=1).relu()[0].detach().cpu().numpy()
        if heatmap.max() > 0:
            height, width = preview.shape[:2]
            heatmap = cv2.resize(heatmap / heatmap.max(), (width, height))
            opacity = np.clip((heatmap - 0.35) * 1.05, 0, 0.65)[..., None]
            preview = (preview * (1 - opacity) + np.array([255, 75, 32]) * opacity).astype(np.uint8)
            highlighted = True
    return defect, highlighted, Image.fromarray(preview)


@app.get('/')
def index():
    return render_template('index.html')


@app.errorhandler(413)
def upload_too_large(error):
    return jsonify(error='Choose an image smaller than 12 MB.'), 413


@app.post('/predict')
def predict():
    mode = request.form.get('mode', 'aircraft')
    if mode not in {'aircraft', 'pill'}:
        return jsonify(error='Choose aircraft or pill inspection.'), 400
    upload = request.files.get('image')
    if not upload:
        return jsonify(error='Choose an image first.'), 400

    try:
        with Image.open(upload.stream) as source:
            if source.format not in {'JPEG', 'PNG', 'WEBP'}:
                return jsonify(error='Choose a JPG, PNG or WebP image.'), 400
            if source.width * source.height > 25_000_000:
                return jsonify(error='Choose an image under 25 megapixels.'), 400
            image = ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return jsonify(error='The image could not be opened. Try another JPG, PNG or WebP.'), 400

    try:
        with inference_lock:
            if mode == 'pill':
                defect, highlighted, image = inspect_pill(image)
                boxes = []
            else:
                boxes = inspect_aircraft(image)
                defect = highlighted = bool(boxes)
    except Exception:
        app.logger.exception('%s inspection failed', mode)
        return jsonify(error='The model could not analyze this image. Check the server log.'), 500

    buffer = BytesIO()
    image.thumbnail((1600, 1600))
    image.save(buffer, format='JPEG', quality=90)
    preview = base64.b64encode(buffer.getvalue()).decode('ascii')
    return jsonify(mode=mode, defect=defect, boxes=boxes, highlighted=highlighted, image=f'data:image/jpeg;base64,{preview}')


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5051)
