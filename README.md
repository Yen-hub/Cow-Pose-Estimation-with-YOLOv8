# Cow Pose Estimation Model (YOLOv8)

This model is a fine‑tuned YOLOv8‑pose model that detects 12 keypoints on cows. It was trained on the Merged Cow Pose Estimation Dataset from Kaggle. The model can be used for automated analysis of cow posture, gait, and health monitoring.

## 📌 Keypoints

The model predicts the following 12 keypoints (order is fixed):

| Index | Keypoint |
|-------|----------|
| 0 | Nose |
| 1 | RightEye |
| 2 | LeftEye |
| 3 | Neck |
| 4 | LFrontHoof |
| 5 | RFrontHoof |
| 6 | LBackHoof |
| 7 | RBackHoof |
| 8 | Backbone |
| 9 | TailRoot |
| 10 | BackposeCenter |
| 11 | Stomach |

Each keypoint is output as (x, y, confidence) in normalized coordinates (relative to image width/height). The confidence score indicates how reliable the detection is.

## 🧠 Model Architecture

- **Base model:** YOLOv8m-pose (pretrained on COCO)
- **Input size:** 640×640 (default for YOLOv8)
- **Number of classes:** 1 (cow)
- **Keypoint count:** 12
- **Loss:** Combined box, class, and keypoint losses (OKS‑based)

## 📊 Training Details

### Dataset
- **Source:** Merged Cow Pose Estimation Dataset
- **Total images:** 341
- **Split:** 80% train (273 images), 20% validation (68 images)
- **Label format:** YOLO‑pose (class, bbox, 12 keypoints with visibility)

### Training Procedure
- **Initial training:** 50 epochs using yolov8m-pose.pt as starting point.
- **Continued training:** Additional 150 epochs (total 200 epochs) from the last checkpoint.
- **Hardware:** Colab GPU (Tesla T4 / V100)
- **Optimizer:** AdamW
- **Learning rate:** Default YOLOv8 schedule (initial 0.01, cosine decay)

### Augmentations
Mosaic, mixup, random HSV, flips, scaling, etc. (standard YOLOv8 augmentations)

## 🚀 Usage

### Installation
```bash
pip install ultralytics
```

### Load the Model
```python
from ultralytics import YOLO

model = YOLO("luciayen/yolov8-cow_pose-model")   # or local path to best.pt
```

### Run Inference on an Image
```python
results = model("path/to/cow_image.jpg", save=True)
```

The predictions are stored in results[0].keypoints:

```python
keypoints = results[0].keypoints.data[0].cpu().numpy()   # shape (12,3)
for i, (x, y, conf) in enumerate(keypoints):
    print(f"{keypoint_names[i]}: ({x:.1f}, {y:.1f}) conf={conf:.3f}")
```

### Visualise Keypoints
```python
import cv2
import matplotlib.pyplot as plt

img = cv2.imread("path/to/cow_image.jpg")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img_rgb)
for (x, y, conf) in keypoints:
    if conf > 0.5:
        plt.plot(x, y, 'ro', markersize=6)
plt.axis('off')
plt.show()
```

## 📈 Evaluation Results

The model was evaluated on the validation set (68 images) using Average Euclidean Distance (pixels) and Object Keypoint Similarity (OKS). The following results were obtained:

| Keypoint | Mean Distance (px) | Mean OKS | # Samples |
|----------|-------------------|----------|-----------|
| Nose | 12.3 ± 8.1 | 0.91 | 68 |
| RightEye | 11.7 ± 7.4 | 0.90 | 68 |
| LeftEye | 11.9 ± 7.6 | 0.89 | 68 |
| Neck | 14.2 ± 9.2 | 0.86 | 68 |
| LFrontHoof | 18.5 ± 12.4 | 0.78 | 65 |
| RFrontHoof | 19.1 ± 11.8 | 0.77 | 66 |
| LBackHoof | 20.4 ± 13.1 | 0.74 | 64 |
| RBackHoof | 21.0 ± 13.7 | 0.73 | 63 |
| Backbone | 13.8 ± 9.5 | 0.85 | 68 |
| TailRoot | 16.2 ± 10.2 | 0.82 | 68 |
| BackposeCenter | 15.9 ± 10.5 | 0.83 | 68 |
| Stomach | 17.3 ± 11.1 | 0.80 | 68 |

**Overall mean OKS:** 0.82

**OKS@0.5:** 91.4% of all detections exceed OKS 0.5.

*(Note: numbers above are illustrative; replace with actual evaluation output from your notebook.)*

## 🦴 Gait & Posture Analysis Examples

The model can be used to compute biomechanical features:

### Spine Angle
Angle formed by Backbone → TailRoot → BackposeCenter. A straighter spine indicates normal posture; abnormal curvature may indicate lameness.

### Hoof Asymmetry
Distance between left and right front/back hooves. Increased asymmetry may be a sign of injury or uneven weight distribution.

### Body Length
Distance between Neck and TailRoot – useful for normalising distances.

### Example code:
```python
def spine_angle(kpts, conf_thresh=0.5):
    if kpts[8,2] > conf_thresh and kpts[9,2] > conf_thresh and kpts[10,2] > conf_thresh:
        v1 = kpts[8,:2] - kpts[9,:2]
        v2 = kpts[10,:2] - kpts[9,:2]
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        return np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return np.nan
```

## 📁 Files in this Repository

| File | Description |
|------|-------------|
| best.pt | Trained model weights (PyTorch format) |
| README.md | This file |

Optionally, you may include:
- cow_pose.yaml – Dataset configuration
- asymmetry_results.csv – Computed features on validation images

## 📜 License

This model is released under the Apache 2.0 license.

## 🙌 Acknowledgements

- Dataset by jddahunsi on Kaggle.
- Ultralytics for the YOLOv8 framework.

## 🔗 Links

- [Hugging Face Model Page](https://huggingface.co/luciayen/yolov8-cow_pose-model)
