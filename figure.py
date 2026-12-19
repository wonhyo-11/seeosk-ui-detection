"""Render the paired probe directly from the synthetic layout, seed 0."""
import json
import cv2
import numpy as np
from evaluate import DATA, match
from probe import menu

canvas = np.full((1580, 1790, 3), (42,29,15), np.uint8)
cases = json.loads(DATA.read_text())["cases"]
palette = [(130,153,0),(56,68,233),(225,95,74)]
for col, group in enumerate(("list", "grid"), 1):
    item = next(c for c in cases if c["id"]=="0" and c["group"]==group)
    image, labels, sold = menu(0, col)
    assert labels == item["truth"] and sold == item["disabled"]
    groups = match(item)
    for boxes, color in zip(groups, palette):
        for b in boxes:
            x,y,u,v = (int(round(x)) for x in b[:4])
            cv2.rectangle(image,(x,y),(u,v),color,5,cv2.LINE_AA)
    x = 65 + (col-1)*860
    canvas[130:1410,x:x+800] = image
    cv2.putText(canvas, f"0{col}    /    {group.upper()} VIEW", (x,85),
                cv2.FONT_HERSHEY_SIMPLEX,1.42,(248,244,233),3,cv2.LINE_AA)
    for i, (items, color, label) in enumerate(zip(groups,palette,["hits","extra","missed"])):
        xx = x + i*265
        cv2.rectangle(canvas,(xx,1477),(xx+29,1506),color,-1)
        cv2.putText(canvas, f"{len(items)} {label}",(xx+48,1505),
                    cv2.FONT_HERSHEY_SIMPLEX,1.07,(248,244,233),2,cv2.LINE_AA)
cv2.imwrite("comparison.png",canvas)
