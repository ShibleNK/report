# Meningioma Segmentation — Comparative Analysis

---

## 1. Which Technique Best Highlights the Abnormal Region?

**Watershed** best highlights the abnormal region in this codebase, but only after careful pre-processing.

| Method | How it targets the tumor |
|---|---|
| **Otsu Thresholding** | Finds a global threshold automatically. Works if the tumor is bright and distinct, but thresholds the whole image — skull, scalp, and tissue all get included |
| **K-Means (K=4)** | Groups pixels into 4 intensity clusters. The tumor may land in its own cluster if bright enough, but cluster assignment is not spatially aware |
| **Watershed** | Uses seeded region growing from `sure_fg` markers derived from `distanceTransform`. With an ROI mask and border cleanup applied, it isolates the tumor boundary specifically |

<img src="/reports/otsu_thresh.png" alt="Otsu Thresholding">

<img src="/reports/kmeans.png" alt="kmeans">

<img src="/reports/watershed.png" alt="Watershed">


**Why Watershed wins here:** The code manually restricts the region of interest using:
```python
roi_mask[int(h*0.15):int(h*0.45), int(w*0.25):int(w*0.55)] = 255
tumor_mask = cv2.bitwise_and(tumor_mask, roi_mask)
```
This forces the algorithm to focus only on the expected tumor zone, giving it a precision advantage over Otsu and K-Means which operate globally.

---

## 2. How Noise and Intensity Variation Affect Each Method

### Otsu Thresholding
- Highly sensitive to intensity variation across the image
- MRI images often have **intensity inhomogeneity** (brighter center, darker edges) due to the RF field — Otsu picks one global threshold and fails where local intensity shifts
- Gaussian blur before thresholding (as done in the code) helps reduce noise, but cannot fix global vs. local intensity mismatch
- A single noisy bright pixel can shift the Otsu threshold and misclassify large regions

<img src="/reports/otsu_tumor_notumor.png" alt="Otsu Thresholding">

### K-Means Clustering
- More robust to global intensity variation than Otsu since it groups by similarity across the whole image
- However, it is sensitive to **initialization** (`cv2.KMEANS_RANDOM_CENTERS`) — different runs can produce different cluster assignments
- Noise creates outlier pixels that get pulled into the wrong cluster, blurring boundaries
- MRI artifacts (ringing, ghosting) can create spurious clusters

<img src="/reports/kmeans_clustering.png" alt="K-Means">


### Watershed
- The most noise-sensitive of the three if markers are poorly placed
- In this code, `GaussianBlur` and `morphologyEx(MORPH_OPEN)` are used to suppress noise before computing markers:
```python
blur = cv2.GaussianBlur(gray, (5,5), 0)
opening = cv2.morphologyEx(tumor_mask, cv2.MORPH_OPEN, kernel, iterations=2)
```
- Without this pre-processing, small noise peaks generate spurious seeds, causing **over-segmentation** (too many small regions)
- Intensity variation in the background led to the skull arc appearing in `sure_bg` — which is why the ROI mask + border mask fix was necessary

<img src="reports/watershed.png" alt="Watershed Algorithm">

---

## 3. Does Watershed Improve Boundary Detection Compared to Others?

**Yes — when properly seeded, Watershed produces significantly sharper and more anatomically accurate boundaries.**

| Method | Boundary Quality |
|---|---|
| Otsu | Produces a binary mask — boundary is just the edge of the thresholded blob. Jagged and includes non-tumor tissue |
| K-Means | Boundaries follow cluster transitions, not true anatomical edges. Smooth but often incorrect |
| Watershed | Boundaries follow actual intensity gradients in the image. Can trace the tumor margin closely |

The key evidence in this code is:
```python
dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
_, sure_fg = cv2.threshold(dist_transform, 0.5*dist_transform.max(), 255, 0)
```
The distance transform ensures the foreground seed is placed at the **center of the bright region**, far from any ambiguous boundary — this makes the final watershed boundary more stable and accurate.

<img src="/reports/watershed_boundary.png" alt="Watershed Algorithm Boundary">

**Limitation:** Watershed is only better if the markers are correct. A bad seed produces a worse boundary than Otsu.

---

## 4. How the Choice of K Impacts K-Means Results

The code uses `K=4`:
```python
k = 4
_, labels, centers = cv2.kmeans(pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
```

| K value | Effect on segmentation |
|---|---|
| **K=2** | Only separates bright vs. dark — tumor may merge with skull |
| **K=3** | Separates background, mid-tissue, bright regions — tumor may appear but skull bleeds in |
| **K=4** | Adds enough granularity that tumor (very bright), skull (bright), gray matter, and background can separate into distinct clusters |
| **K=5+** | Over-segments — tumor splits into multiple sub-clusters, losing coherence |

<img src="/reports/k=2.png" alt="K-Means with K=2">

<img src="/reports/k=3.png" alt="K-Means with K=3">

<img src="/reports/kmeans.png" alt="K-Means with K=4">

**K=4 is a reasonable choice for T1-weighted MRI meningioma images** because meningiomas are typically hyperintense and can be distinguished from surrounding tissue at this granularity. However, the correct K varies per image and is not guaranteed to isolate only the tumor.

**Practical issue:** The code applies K-Means to a grayscale image treated as 3-channel after `COLOR_GRAY2RGB`, so all 3 channels are identical. This means K-Means is effectively doing 1D clustering on intensity values — not true color segmentation.

---

## 5. Which Method (or Combination) Would Be Most Reliable for Real Medical Use?

No single method here is production-ready alone. The most reliable approach combines all three in a pipeline:

### Recommended Pipeline

```
Gaussian Blur
      ↓
Otsu Thresholding  →  coarse mask of bright regions
      ↓
ROI masking        →  restrict to known tumor zone
      ↓
K-Means (K=4)      →  identify the brightest cluster as candidate tumor
      ↓
Watershed          →  refine the boundary using gradient information
      ↓
Final segmentation
```

### Why each step is still needed

| Step | Role |
|---|---|
| **Otsu** | Fast, automatic — good for initial bright-region isolation |
| **K-Means** | Handles multi-intensity tissue — better than binary threshold for separating tumor from skull |
| **Watershed** | Provides precise boundary delineation using image gradients |

### What's missing for real clinical use

- **No intensity normalization** — MRI intensity varies across scanners and sessions; normalization (e.g., z-score, histogram equalization) should precede all methods
- **No 3D context** — real tumor segmentation uses volumetric (3D) data across slices, not single 2D frames
- **No validation metric** — Dice coefficient or IoU against a radiologist-annotated ground truth mask is needed to measure accuracy
- **ROI is hardcoded** — the fixed coordinates (`h*0.15`, `w*0.25`, etc.) will fail on images where the tumor is in a different location

For real medical deployment, deep learning models (e.g., **U-Net** trained on annotated MRI data) outperform all classical methods, but the pipeline above remains valuable for **explainability, prototyping, and resource-constrained environments**.