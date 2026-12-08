# BugBytes MothBox

A Raspberry Pi 5 insect-detection prototype built for the BugBytes track of the October 2026 NC State Plant Sciences Initiative Hackathon. It uses a YOLOv8n model to locate and classify paper insect cutouts in a live camera feed.

## Run locally

Create a virtual environment with Python 3.10 or newer and install the dependencies.

```sh
python -m venv .venv
# Activate .venv using your shell's activation command.
python -m pip install -r requirements.txt
python test_webcam.py
```

The webcam script opens camera index 0, displays bounding boxes, and prints the number, class, and confidence of detections in each frame with detections. Press **q** in the preview to quit.

On Raspberry Pi 5, run `python pi_detect.py` in a desktop session or a VNC session. The script requests 640×480 and prints the class and confidence for each detection. If your Pi camera setup requires the libcamera V4L2 compatibility wrapper, launch it with `libcamerify python pi_detect.py`. Both scripts load the included checkpoint from `models/best.pt` and use a confidence threshold of 0.50.

## Training and evaluation

[The Colab notebook](notebooks/train_yolov8.ipynb) records the hackathon training experiments, including 50- and 60-epoch runs at 640 pixels and an ONNX export. Set `ROBOFLOW_API_KEY` in the notebook environment using a credential with access to the team's Roboflow project, or update the dataset configuration to use your own annotated images. The dataset is obtained separately through Roboflow.

The recorded runs used 20 images with 80 annotations. The hackathon notebook reuses the training split for validation, so its reported 0.995 mAP@50 measures fit on those images. Use a separate held-out split for an independent evaluation. The prototype was developed for indoor collages.

The training notebook was adapted from [Roboflow's YOLOv8 notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/train-yolov8-object-detection-on-custom-dataset.ipynb).
