# ⚽ Football Player Detection (YOLOv8)

Real-time object detection pipeline for detecting **players**, **goalkeepers**, **referees**, and the **ball** in football match footage using a custom fine-tuned **YOLOv8n** model and OpenCV.

Fine-tuned for 50 epochs (`imgsz=576`) on the Roboflow Football Players Detection dataset.

📁 Structure

train_yolov8.ipynb — Google Colab notebook for dataset loading and model training.

best.pt — Trained YOLOv8n weights.

inference.py — OpenCV real-time video inference script.
