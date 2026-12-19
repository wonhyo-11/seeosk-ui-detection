"""Re-score the published detections. Python 3.10+, no third-party dependencies."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

DATA = Path(__file__).parent / "data" / "detections.json"


def iou(a, b):
    overlap = 1
    for d in (0, 1):
        overlap *= max(0, min(a[d+2], b[d+2]) - max(a[d], b[d]))
    area = lambda box: (box[2]-box[0]) * (box[3]-box[1])
    union = area(a) + area(b) - overlap
    return overlap / union if union > 0 else 0


def match(case, conf=.35, threshold=.50):
    """Greedy, confidence-ordered, one-to-one assignment within one screen."""
    missed = list(case["truth"])
    hits, extras = [], []
    for pred in sorted(case["predictions"], key=lambda p: -p[4]):
        if pred[4] < conf:
            break
        best = max(missed, key=lambda gt: iou(gt, pred), default=None)
        if best is not None and iou(best, pred) >= threshold:
            missed.remove(best)
            hits.append(pred)
        else:
            extras.append(pred)
    return hits, extras, missed


def summarize(cases, conf=.35, threshold=.5):
    counts = defaultdict(lambda: [0]*6)
    for c in cases:
        hits, extras, missed = match(c, conf, threshold)
        sold = sum(any(iou(p, box) >= threshold for p in extras) for box in c["disabled"])
        row = [1, len(hits), len(extras), len(missed), int(not extras and not missed), sold]
        counts[c["group"]] = [a+b for a, b in zip(counts[c["group"]], row)]
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", nargs="?", type=Path, default=DATA)
    parser.add_argument("--conf", type=float, default=.35)
    parser.add_argument("--iou", type=float, default=.50)
    args = parser.parse_args()
    if not .05 <= args.conf <= 1 or not 0 < args.iou <= 1:
        parser.error("confidence must be 0.05–1 and IoU must be > 0 and <= 1")
    rows = summarize(json.loads(args.file.read_text())["cases"], args.conf, args.iou)
    print("group     n    TP    FP    FN   exact  sold-out hits  precision    recall")
    for group, (n, tp, fp, fn, exact, sold) in rows.items():
        fmt = lambda d: f"{tp/d:.2%}" if d else "n/a"
        print(f"{group:8} {n:3} {tp:5} {fp:5} {fn:5} {exact:6} "
              f"{str(sold) if group != 'original' else 'n/a':>14} {fmt(tp+fp):>10} {fmt(tp+fn):>9}")
