#!/usr/bin/env python3
"""Run the real handler.py on one image, without RunPod.

Usage (from this folder):
    python test_handler_locally.py IMAGE [--weights best.pt] [--conf 0.25] [--out boxes.png]
"""

import argparse
import base64
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", type=Path, help="save the image with boxes drawn on it")
    args = ap.parse_args()

    for path in (args.image, args.weights):
        if not path.exists():
            sys.exit(f"Not found: {path}")

    # handler.py loads the model on import, so choose the weights first.
    os.environ["MODEL_LOCAL_PATH"] = str(args.weights)
    import handler

    image_bytes = args.image.read_bytes()
    response = handler.handler({
        "input": {
            "image": base64.b64encode(image_bytes).decode("utf-8"),
            "confidence": args.conf,
        }
    })
    print(json.dumps(response, indent=2))
    if not response["success"]:
        sys.exit(f"Handler error: {response['error']}")

    print(f"{response['count']} detections: "
          f"{dict(Counter(d['class_name'] for d in response['detections']))}")

    if args.out:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        draw = ImageDraw.Draw(image)
        for d in response["detections"]:
            draw.rectangle(d["bbox"], outline="red", width=3)
            draw.text((d["bbox"][0] + 5, d["bbox"][1] + 5),
                      f"{d['class_name']} {d['confidence']:.2f}", fill="red")
        image.save(args.out)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
