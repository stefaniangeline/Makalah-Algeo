import cv2
import os
import glob

IN_DIR = "data/raw"
OUT_DIR = "data/host"
os.makedirs(OUT_DIR, exist_ok=True)

paths = sorted(glob.glob(os.path.join(IN_DIR, "*.png")))
MAX_N = 10
paths = paths[:MAX_N]

if len(paths) == 0:
    raise FileNotFoundError(f"There are no PNG files in {IN_DIR}")

for p in paths:
    img = cv2.imread(p, 0)  
    if img is None:
        print(f"[SKIP] Failed to read: {p}")
        continue

    img = cv2.resize(img, (512, 512))
    base = os.path.splitext(os.path.basename(p))[0]
    out_path = os.path.join(OUT_DIR, f"host_{base}.png")

    cv2.imwrite(out_path, img)
    print("[OK] saved:", out_path)

print("Done. Total host has been created:", len(paths))
print("\n")
