import json
import os
import sys
import urllib.request

import cv2
import numpy as np

URL = (
    "https://huggingface.co/opencv/object_detection_yolox/resolve/main/"
    "object_detection_yolox_2022nov.onnx"
)
MODEL = "detector.onnx"
MIN_SCORE = 0.5
SIZE = 640
STRIDES = [8, 16, 32]

with open("labels.json") as file:
    coco = json.load(file)["coco"]
NAMES = [coco[key] for key in sorted(coco, key=int)]

if not os.path.exists(MODEL):
    print("Downloading the detector (36 MB), only the first time...")
    urllib.request.urlretrieve(URL, MODEL)
net = cv2.dnn.readNetFromONNX(MODEL)

cells = [SIZE // stride for stride in STRIDES]
GRID = np.concatenate([np.indices((n, n))[::-1].reshape(2, -1).T for n in cells])
STRIDE = np.concatenate([np.full((n * n, 1), s) for n, s in zip(cells, STRIDES)])


def detect(photo):
    height, width = photo.shape[:2]
    scale = min(SIZE / height, SIZE / width)
    small = cv2.resize(photo, (round(width * scale), round(height * scale)))
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[:small.shape[0], :small.shape[1]] = small

    net.setInput(cv2.dnn.blobFromImage(canvas))
    output = net.forward()[0]

    centres = (output[:, :2] + GRID) * STRIDE
    sizes = np.exp(output[:, 2:4]) * STRIDE
    scores = output[:, 4:5] * output[:, 5:]
    class_ids = scores.argmax(axis=1)
    confidences = scores.max(axis=1)

    boxes = (np.hstack([centres - sizes / 2, sizes]) / scale).astype(int)
    keep = cv2.dnn.NMSBoxesBatched(
        boxes.tolist(), confidences.tolist(), class_ids.tolist(), MIN_SCORE, 0.5
    )
    return [(NAMES[class_ids[i]], confidences[i], boxes[i]) for i in keep]


path = sys.argv[1] if len(sys.argv) > 1 else "photos/parking_lot.jpg"
photo = cv2.imread(path)
if photo is None:
    sys.exit("Cannot read the photo: " + path)

for name, score, (x, y, w, h) in detect(photo):
    label = f"{name} {score:.0%}"
    print(label)
    cv2.rectangle(photo, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(photo, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

cv2.imwrite("result.jpg", photo)
print("Saved result.jpg")
