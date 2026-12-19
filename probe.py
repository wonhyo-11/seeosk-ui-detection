"""Build an independent menu layout and evaluate a local end-to-end YOLO ONNX export."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def menu(seed, columns):
    """Paired layouts use the same products and sold-out slots. Coordinates are xyxy."""
    rng = random.Random(seed)
    image = np.full((1280, 800, 3), (244, 247, 248), dtype=np.uint8)
    ink = (52, 45, 18)
    accent = rng.choice([(80, 90, 180), (92, 117, 12), (164, 75, 60)])
    sold = rng.sample(range(8), 2)
    items = rng.sample("Latte Mocha Tea Juice Cocoa Espresso Soda Chai Matcha Milk".split(), 8)
    boxes, disabled = [], []

    def label(text, x, y, size, color=ink):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)

    label("FIELD CAFE", 40, 66, 1.15)
    label("Drinks   /   Select an item", 40, 120, .78)
    for j, name in enumerate(items):
        x, y = 40 + j % columns * (736 // columns), 164 + j // columns * (123 * columns)
        w, h = 736 // columns - 16, 123 * columns - 14
        box = [x, y, x + w, y + h]
        inactive = j in sold
        (disabled if inactive else boxes).append(box)
        color = (163, 166, 166) if inactive else accent
        cv2.rectangle(image, (x, y), (x + w, y + h), (226, 228, 228) if inactive else (255,)*3, -1)
        cv2.rectangle(image, (x, y), (x + w, y + h), (205, 210, 211), 2)
        cx, cy = (x + 65, y + 53) if columns == 1 else (x + w // 2, y + 68)
        cv2.circle(image, (cx, cy), 37, color, -1, cv2.LINE_AA)
        cv2.circle(image, (cx, cy), 26, (245, 247, 247), 3, cv2.LINE_AA)
        tx, ty = (x + 133, y + 65) if columns == 1 else (x + 22, y + 156)
        label(name, tx, ty, .89, color if inactive else ink)
        px, py = (x + 516, y + 65) if columns == 1 else (x + 22, y + 202)
        price = rng.randint(3, 8)
        label("SOLD OUT" if inactive else f"$ {price}.00", px, py, .74, color)
    label("No items selected", 40, 1220, .82)
    return image, boxes, disabled


def detect(session, image):
    h, w = image.shape[:2]
    r = 640 / max(h, w)
    nw, nh = round(w * r), round(h * r)
    x, y = (640 - nw) // 2, (640 - nh) // 2
    padded = np.full((640, 640, 3), 114, np.uint8)
    padded[y:y+nh, x:x+nw] = cv2.resize(image, (nw, nh))
    tensor = cv2.dnn.blobFromImage(padded, 1/255., swapRB=True)
    rows = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
    assert rows.shape[1] == 6, "Expected end-to-end xyxy, score, class export"
    out = []
    for a, b, c, d, score, cls in rows.tolist():
        if score >= .05 and cls == 0:
            coords = [(a-x)/r, (b-y)/r, (c-x)/r, (d-y)/r]
            out.append([round(max(0, min(v, lim)), 3) for v, lim in zip(coords, [w,h,w,h])]
                       + [round(score, 7)])
    return out


def cases(archive):
    if archive:
        with ZipFile(archive) as z:
            for key in sorted(z.namelist()):
                if not key.startswith("test/images/") or not key.endswith(".png"):
                    continue
                img = cv2.imdecode(np.frombuffer(z.read(key), np.uint8), cv2.IMREAD_COLOR)
                h, w = img.shape[:2]
                truth = []
                for line in z.read(key.replace("/images/", "/labels/")[:-4]+".txt").splitlines():
                    _, x, y, bw, bh = map(float, line.split())
                    truth.append([round(v, 3) for v in
                                  ((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h)])
                yield "original", Path(key).stem, img, truth, []
    for seed in range(30):
        for col in (1, 2):
            yield ("list" if col == 1 else "grid"), str(seed), *menu(seed, col)


def main():
    import onnxruntime as ort
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--archive", type=Path, help="Optional original training archive")
    p.add_argument("--output", type=Path, default=Path("local.json"))
    args = p.parse_args()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])
    records = []
    for group, key, img, targets, disabled in cases(args.archive):
        records.append(dict(group=group, id=key, truth=targets, disabled=disabled,
                            predictions=detect(session, img)))
    result = dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), cases=records)
    args.output.write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf8")
    print(len(records), "screens evaluated")


if __name__ == "__main__":
    main()
