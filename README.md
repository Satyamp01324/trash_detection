# Floating & Marine Trash Detection (YOLO)

An intelligent computer vision system powered by YOLOv8 and YOLO11 to detect floating plastic litter, bottles, bags, cans, and marine debris in rivers, lakes, ponds, and shoreline water surfaces.

---

## 🌟 Key Features

- **SAHI Sliced Inference (Slicing Aided Hyper Inference)**: Automatically upscales low-resolution photos and slices images into overlapping tiles (plus full-frame context) so small, dense, partially submerged, and aerial trash items are detected with much higher recall.
- **Multi-Model Support & Combined Ensemble**:
  - **SAHI Multi-Model Ensemble (Default)**: Runs 4 complementary trash detectors in parallel with trash-only filtering, cross-model NMS merging, and giant/enclosing cluster-box suppression:
    - **Floating Plastic & River Litter (YOLOv8)** — tight boxes on bottles, cups, bags, and cans
    - **TACO Waste & Litter (YOLO11-Seg)** — 60-class litter segmentation (clear bottles, cans, caps, styrofoam, wrappers, etc.)
    - **TUD-GV Floating Litter (YOLO26s)** — river/canal and aerial floating litter patches
    - **Deep-Sea Debris (YOLOv8-Seg)** — underwater/marine debris (filtered to `trash_*` classes only)
- **Interactive Gradio Web UI (Images & Videos)**:
  - **Image Detection tab**: Upload images or select sample photos, tune confidence/IoU and SAHI tile settings, and view detailed category/model breakdowns.
  - **Video Detection tab**: Upload short videos (e.g. 5–10s `.mp4`/`.mov`/`.avi`/`.webm`) to stream **live frame-by-frame previews** during processing, track **unique trash objects (`#ID`)** across frames, and export a browser-playable **H.264 MP4**.
- **Batch & Video CLI**: Run SAHI ensemble detections on folders of images or on video files and save annotated outputs plus `summary.json`.
- **Auto-Model Download**: Missing weights are automatically downloaded from Hugging Face on the first run.

---

## 📁 Repository Structure

```text
├── app.py                     # Interactive Gradio web application (Image & Video tabs)
├── detector.py                # Shared SAHI + multi-model ensemble detection engine
├── video_pipeline.py          # Video streaming detection, IoU tracking & H.264 export
├── predict.py                 # Batch image or video CLI (saves outputs + summary.json)
├── train.py                   # Model training script
├── download_models.py         # Automatic weight downloader from Hugging Face
├── run.bat                    # Windows 1-click launcher
├── requirements.txt           # Project dependencies
├── floating_trash_yolo/       # Dataset directory
│   ├── classes.txt            # Target class names
│   ├── data.yaml              # Dataset configuration
│   ├── images/                # Train, Val, and Test images
│   └── labels/                # Label annotations
└── models/                    # Model weights directory (auto-downloaded)
```

---

## 🚀 Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/Satyamp01324/trash_detection.git
cd trash_detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Web Interface
```bash
python app.py
```
Open **[http://127.0.0.1:7860](http://127.0.0.1:7860)** in your web browser.

*(Optional: set `GRADIO_SHARE=1` to generate a temporary public Gradio link.)*

---

## 📊 Batch & Video Inference

To run SAHI ensemble detection on all images in `floating_trash_yolo/images/test/`:

```bash
python predict.py
```
Annotated detection images and `summary.json` will be saved to `predictions/test_results/`.

Custom image or video examples:
```bash
python predict.py --source path/to/images --conf 0.12 --slice-size 320 --overlap 0.30
python predict.py --source path/to/video.mp4 --target-fps 2.0 --out predictions/video_results
python predict.py --no-sahi  # disable sliced inference
```

---

## 🏋️ Training Custom Models

To fine-tune or train a model with your own labeled YOLO annotations:

```bash
python train.py
```

---

## 🛠️ Models & Citations

- **Floating Plastic YOLOv8**: Trained on floating riverine and aquatic plastic waste (`Manohar150103/floating-plastic-yolov8`).
- **TACO YOLO11s-Seg**: 60-class litter segmentation trained on TACO (`berkimren/taco-yolo11s-seg-640-v1`).
- **TUD-GV Floating Litter YOLO26s**: High-resolution floating freshwater/canal litter detector (`berkimren/tudgv-litter-yolo26s-1280-v1`).
- **TACO YOLO11s (Legacy)**: Trained on the Trash Annotations in Context dataset (`fabiocigaina/TACO-yolo11s`).
- **Deep-Sea Marine Trash**: Trained on underwater ROV marine debris (`Krishna-Jaiswal/yolov8m-marine-trash`).
- **SAHI**: Slicing Aided Hyper Inference (`sahi`) for small and dense object detection.
