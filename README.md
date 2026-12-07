# Things-Detector

A real-time computer vision project in Python using **OpenCV** and **SSD MobileNet V3** (trained on the COCO dataset). It captures live video from the webcam, detects objects on screen, and displays bounding boxes along with class names and confidence percentages.

## Features
- **Live Webcam Detection:** Reads real-time frames using `cv2.VideoCapture(0)` and resizes them to `1000x650`.
- **Pre-Trained DNN Model:** Uses `cv2.dnn_DetectionModel` with `frozen_inference_graph.pb` and `ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt`.
- **Confidence & NMS Filtering:** Applies a confidence threshold of `0.5` and an NMS threshold of `0.4` to reduce overlapping detections.
- **Visual Labels:** Draws green bounding boxes and confidence percentages (`%`) directly on detected objects.
- **Easy Exit:** Press `q` on the display window to stop the camera and close windows.

## Project Structure
```text
Things-Detector/
├── main.py              # Replace with your Python script filename
└── The Model/
    ├── thing.names
    ├── frozen_inference_graph.pb
    └── ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt

Installation
Install OpenCV:
pip install opencv-python

How to Run
1. Make sure all model files are inside ./The Model.

2.Run the Python script:
python main.py

3. Press q to quit.
