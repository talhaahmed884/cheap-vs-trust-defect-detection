"""Rung 6: small YOLO (ultralytics). Builds per-fold YOLO dataset folders, trains,
and turns detections into an image-level label (defective if any class-0 box
is above a confidence threshold chosen on training data).
"""
