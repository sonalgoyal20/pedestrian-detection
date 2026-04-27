# Pedestrian Detection using YOLOv4-Tiny

This repository contains a real-time pedestrian detection system implemented using Python and OpenCV's Deep Neural Network (DNN) module. By leveraging the YOLOv4-tiny architecture, the project achieves a balance between computational efficiency and detection accuracy, making it suitable for processing video streams in real-time environments.

---

## Technical Overview

The core of this project is the pedestrian_detection function, which processes individual video frames through several critical stages:

1. Blob Preprocessing: The input image is converted into a 416x416 blob, normalized by a factor of 1/255.0 to ensure pixel values are within a range the neural network can interpret efficiently.
2. Forward Pass: The blob is fed into the YOLOv4-tiny model. The model predicts bounding boxes and class probabilities for various objects.
3. Filtering & Non-Maxima Suppression (NMS): To ensure the system specifically targets humans, detections are filtered based on a "person" class ID and a minimum confidence threshold of 0.2. Furthermore, NMS is applied with a threshold of 0.3 to eliminate redundant, overlapping boxes, ensuring each pedestrian is represented by a single detection.

### Prerequisites

To run this script, you will need the following dependencies installed:

* Python 3.x
* OpenCV (opencv-python)
* NumPy
* Imutils

Additionally, the following YOLOv4-tiny configuration and weight files must be present in the project directory:
* yolov4-tiny.cfg
* yolov4-tiny.weights
* coco.names

---

## Implementation Details

The implementation follows a modular structure, separating the detection logic from the video processing loop.

### Core Functionality
The script utilizes the cv2.dnn.readNetFromDarknet method to load the pre-trained weights. While the current implementation runs on the CPU, there is provisioned code (commented out) to enable CUDA support for users with compatible NVIDIA GPUs, which significantly boosts frame-per-second (FPS) performance.

### Logic Flow
* Input: The system captures frames from a video file (e.g., streetup.mp4).
* Processing: Each frame is resized to a width of 700px to maintain aspect ratio while reducing the computational load.
* Output: Detected pedestrians are enclosed in green bounding boxes and rendered in a live window display.

---

## Usage

1. Clone the repository and navigate to the project folder.
2. Ensure your video file is named streetup.mp4 or update the cv2.VideoCapture path in the script.
3. Execute the script:
   python pedestrian_detection.py
4. Press the ESC key to terminate the video stream.

---

## Considerations and Conclusion

When evaluating this project, one must consider the trade-offs between different YOLO versions. While YOLOv4-tiny is exceptionally fast, it may occasionally struggle with small-scale pedestrians or high-density crowds compared to its "full" counterpart. Conversely, full-scale models often require dedicated hardware to run in real-time.

