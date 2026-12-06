# Mini Project 3 — Can we trust it?

1. **Heatmap-in-box**: Grad-CAM (classifiers), EigenCAM (YOLO); fraction of heatmap
   energy inside the ground-truth boxes, over all test images, mean ± std.
   The SVM has no gradients: use occlusion sensitivity or leave it out.
2. **Background masking**: HSV mask + morphology removes sky/background; report each
   model's accuracy drop on masked test images.
3. **Stability**: std across folds and seeds (from MP1/MP2).

Outputs go to `results/mp3/`.
