# coin_ws_skimage_robust.py
# pip install opencv-python scikit-image scipy imutils numpy

import argparse, cv2, numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed, clear_border
from skimage.morphology import h_maxima
from skimage.feature import peak_local_max
import imutils

ap = argparse.ArgumentParser() #rice1.png #78 rice grains
ap.add_argument("-i", "--image", default="rice1.jpg", help="path to input image")
ap.add_argument("--hrel", type=float, default=0.065, #0.03
                help="relative h for h-maxima on normalized distance (0..1). Try 0.03–0.10")
ap.add_argument("--min-dist", type=int, default=5, #45
                help="fallback peak_local_max min_distance in pixels")
ap.add_argument("--no-clear-border", action="store_true",
                help="do not drop components touching the border")
args = ap.parse_args()

# --- Load & show input ---
img = cv2.imread(args.image)
if img is None:
    raise FileNotFoundError(args.image)
cv2.imshow("Input", img)

# --- Grayscale & mask
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#THRESH_BINARY_INV if black background, binary if white background
#_, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)#para fondo blanco

#for blackbackground
_, m_bin  = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY  + cv2.THRESH_OTSU)
_, m_inv  = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
mask = m_inv if cv2.countNonZero(m_inv) < cv2.countNonZero(m_bin) else m_bin  # auto-pick

mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8), iterations=1)#2
#mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8), iterations=1)
#if not args.no_clear_border: #if they touch the border deactivate
 #   mask = (clear_border(mask > 0).astype(np.uint8)) * 255

cv2.imshow("Mask (coins=255)", mask)

# --- Distance map (normalize to 0..1 so h is relative) ---
D = ndi.distance_transform_edt(mask > 0).astype(np.float32)
Dn = cv2.normalize(D, None, 0, 1.0, cv2.NORM_MINMAX)
Dn = cv2.GaussianBlur(Dn, (0,0), 1.0)  # gentle smoothing
cv2.imshow("Distance (normalized)", (Dn*255).astype(np.uint8))

# --- Seeds via h-maxima (relative h) ---
h_abs = max(args.hrel * (Dn.max() - Dn.min()), 1e-6)
seeds_bin = h_maxima(Dn, h=h_abs)
markers, n_seeds = ndi.label(seeds_bin)

# Fallback if no seeds found
if n_seeds == 0:
    print("[INFO] h-maxima produced 0 seeds; falling back to peak_local_max …")
    coords = peak_local_max(Dn, min_distance=args.min_dist, labels=(mask > 0))
    seeds_bin = np.zeros_like(Dn, dtype=bool)
    if coords.size:
        seeds_bin[tuple(coords.T)] = True
    markers, n_seeds = ndi.label(seeds_bin)

#print(f"[INFO] seeds: {n_seeds}")
# visualize seeds
seed_viz = img.copy()
ys, xs = np.where(seeds_bin)
for (x, y) in zip(xs, ys):
    cv2.circle(seed_viz, (int(x), int(y)), 5, (0, 0, 255), 2)
cv2.imshow("Seeds", seed_viz)

# --- Watershed ---
labels = watershed(-Dn, markers, mask=(mask > 0))

# --- Visualize & count ---
out = img.copy()
label_ids = [l for l in np.unique(labels) if l != 0]
for idx, l in enumerate(label_ids, start=1):
    m = np.uint8(labels == l) * 255
    cnts = imutils.grab_contours(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE))
    if not cnts: 
        continue
    c = max(cnts, key=cv2.contourArea)
    (x, y), r = cv2.minEnclosingCircle(c)
    cv2.circle(out, (int(x), int(y)), int(r), (0,255,0), 1)
    cv2.putText(out, f"#{idx}", (int(x)-12, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

count = len(label_ids)
cv2.putText(out, f"Count: {count}", (15,30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
print(" Count:", count)

cv2.imshow("Output (watershed)", out)
cv2.waitKey(0)
