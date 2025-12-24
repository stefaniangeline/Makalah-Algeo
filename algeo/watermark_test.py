import glob, os
import numpy as np
import cv2
import pywt
import qrcode
import csv
from PIL import Image

# -----------------------------
# Metrics
# -----------------------------
def psnr(img1, img2):
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 99.0
    return 20 * np.log10(255.0 / np.sqrt(mse))

def nc(a, b):
    a = a.astype(np.float32).flatten()
    b = b.astype(np.float32).flatten()
    num = np.sum(a * b)
    den = np.sqrt(np.sum(a*a) * np.sum(b*b))
    if den != 0:
        nc_value = float(num / den)
    else:
        nc_value = 0.0
    return nc_value


# -----------------------------
# Watermark generation (QR)
# -----------------------------
def make_qr_watermark(path="patient_id.png", size=128):
    data = "ID: 123456\nName: John Doe\nDOB: 01-01-2000"
    qr = qrcode.QRCode(box_size=10, border=1)
    qr.add_data(data)
    qr.make(fit=True)
    img = qr.make_image(fill_color='black', back_color='white')
    img = img.resize((size, size))
    img.save(path)
    return cv2.imread(path, 0)

# -----------------------------
# DWT-SVD embed/extract
# -----------------------------
def embed_watermark(host_path, watermark_img, alpha):
    host = cv2.imread(host_path, 0)
    if host is None:
        raise FileNotFoundError(f"Host not found: {host_path}")

    # DWT
    coeffs = pywt.dwt2(host, 'haar')
    LL, (LH, HL, HH) = coeffs

    # resize watermark to LL shape
    wm = cv2.resize(watermark_img, (LL.shape[1], LL.shape[0]), interpolation=cv2.INTER_NEAREST)

    # SVD
    U_h, S_h, Vt_h = np.linalg.svd(LL, full_matrices=False)
    U_w, S_w, Vt_w = np.linalg.svd(wm, full_matrices=False)

    # Embedding
    S_new = S_h + alpha * S_w
    LL_new = U_h @ np.diag(S_new) @ Vt_h

    watermarked = pywt.idwt2((LL_new, (LH, HL, HH)), 'haar')
    watermarked = np.clip(watermarked, 0, 255).astype(np.uint8)

    # generating keys for extraction
    keys = (S_h, U_w, Vt_w, wm.shape)
    return watermarked, keys, wm

def extract_watermark(watermarked_img, keys, alpha):
    S_host, U_w, Vt_w, wm_shape = keys

    LL_star, _ = pywt.dwt2(watermarked_img, 'haar')
    _, S_star, _ = np.linalg.svd(LL_star, full_matrices=False)

    S_ext = (S_star - S_host) / alpha
    wm_rec = U_w @ np.diag(S_ext) @ Vt_w

    wm_rec = wm_rec - wm_rec.min()
    if wm_rec.max() > 0:
        wm_rec = wm_rec / wm_rec.max()
    wm_rec = (wm_rec * 255).astype(np.uint8)

    wm_rec = cv2.resize(wm_rec, (wm_shape[1], wm_shape[0]), interpolation=cv2.INTER_NEAREST)
    return wm_rec

# -----------------------------
# Simple attacks 
# -----------------------------
def attack_jpeg(img, quality=50):
    tmp = "tmp_attack.jpg"
    cv2.imwrite(tmp, img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    out = cv2.imread(tmp, 0)
    os.remove(tmp)
    return out

def attack_gaussian_noise(img, sigma=10):
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    out = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out

def attack_blur(img, k=3):
    return cv2.GaussianBlur(img, (k, k), 0)


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    alpha = 0.02

    host_dir = r"data/host"
    host_paths = sorted(glob.glob(os.path.join(host_dir, "host_*.png")))

    if len(host_paths) == 0:
        raise FileNotFoundError(
            f"There are no file host_*.png in {host_dir}. "
            f"Run prep_host.py batch first to generate host."
        )

    out_dir = "outputs"
    os.makedirs(out_dir, exist_ok=True)

    watermark = make_qr_watermark(size=128)

    rows = []  

    print("=== MULTI-HOST (No Attack) ===")
    for i, host_path in enumerate(host_paths, start=1):
        host = cv2.imread(host_path, 0)
        if host is None:
            print(f"[SKIP] Host not found/readable: {host_path}")
            continue

        watermarked, keys, wm_used = embed_watermark(host_path, watermark, alpha=alpha)

        # Extract (no attack scenario)
        extracted = extract_watermark(watermarked, keys, alpha=alpha)

        psnr_val = psnr(host, watermarked)
        nc_val = nc(wm_used, extracted)

        base = os.path.basename(host_path)
        rows.append([base, psnr_val, nc_val])

        print(f"{i:02d}. {base:28s}  PSNR={psnr_val:.2f} dB   NC={nc_val:.4f}")

        if i == 1:
            cv2.imwrite(os.path.join(out_dir, "watermarked.png"), watermarked)
            cv2.imwrite(os.path.join(out_dir, "extracted.png"), extracted)

            diff = cv2.absdiff(host, watermarked)
            diff_vis = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
            cv2.imwrite(os.path.join(out_dir, "difference_visible.png"), diff_vis)

    if len(rows) == 0:
        raise RuntimeError("No valid hosts were processed. Please check the host images.")


    psnr_list = [r[1] for r in rows]
    nc_list = [r[2] for r in rows]

    avg_psnr = float(np.mean(psnr_list))
    std_psnr = float(np.std(psnr_list, ddof=1)) if len(psnr_list) > 1 else 0.0
    avg_nc = float(np.mean(nc_list))
    std_nc = float(np.std(nc_list, ddof=1)) if len(nc_list) > 1 else 0.0

    print("\n=== SUMMARY (No Attack) ===")
    print(f"Avg PSNR = {avg_psnr:.2f} dB (std={std_psnr:.2f})")
    print(f"Avg NC   = {avg_nc:.4f} (std={std_nc:.4f})")

    # Generate CSV summary
    csv_path = os.path.join(out_dir, "results_no_attack.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["host_file", "psnr_db", "nc"])
        writer.writerows(rows)
        writer.writerow([])
        writer.writerow(["AVERAGE", avg_psnr, avg_nc])
        writer.writerow(["STD", std_psnr, std_nc])

    print(f"\nSaved: {csv_path}")

    print("\n=== ATTACK TEST (Representative Host: first host) ===")

    rep_host_path = host_paths[0]
    rep_host = cv2.imread(rep_host_path, 0)
    if rep_host is None:
        raise FileNotFoundError(f"Representative host not found/readable: {rep_host_path}")


    rep_watermarked, rep_keys, rep_wm_used = embed_watermark(rep_host_path, watermark, alpha=alpha)

    attacked_jpeg = attack_jpeg(rep_watermarked, quality=50)
    attacked_noise = attack_gaussian_noise(rep_watermarked, sigma=10)
    attacked_blur = attack_blur(rep_watermarked, k=3)

    cv2.imwrite(os.path.join(out_dir, "attacked_jpeg_q50.png"), attacked_jpeg)
    cv2.imwrite(os.path.join(out_dir, "attacked_noise_sigma10.png"), attacked_noise)
    cv2.imwrite(os.path.join(out_dir, "attacked_blur_k3.png"), attacked_blur)

    ext_jpeg = extract_watermark(attacked_jpeg, rep_keys, alpha=alpha)
    ext_noise = extract_watermark(attacked_noise, rep_keys, alpha=alpha)
    ext_blur = extract_watermark(attacked_blur, rep_keys, alpha=alpha)

    cv2.imwrite(os.path.join(out_dir, "extracted_after_jpeg.png"), ext_jpeg)
    cv2.imwrite(os.path.join(out_dir, "extracted_after_noise.png"), ext_noise)
    cv2.imwrite(os.path.join(out_dir, "extracted_after_blur.png"), ext_blur)

    nc_jpeg = nc(rep_wm_used, ext_jpeg)
    nc_noise = nc(rep_wm_used, ext_noise)
    nc_blur = nc(rep_wm_used, ext_blur)

    print(f"NC after JPEG Q=50   = {nc_jpeg:.4f}")
    print(f"NC after Noise s=10  = {nc_noise:.4f}")
    print(f"NC after Blur k=3    = {nc_blur:.4f}")

    csv_attack = os.path.join(out_dir, "results_attacks.csv")
    with open(csv_attack, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["attack_type", "nc"])
        writer.writerow(["no_attack (rep)", nc(rep_wm_used, extract_watermark(rep_watermarked, rep_keys, alpha=alpha))])
        writer.writerow(["jpeg_q50", nc_jpeg])
        writer.writerow(["noise_sigma10", nc_noise])
        writer.writerow(["blur_k3", nc_blur])

    print(f"\nSaved: {csv_attack}")

    print("\nSaved representative images in folder:", out_dir)
    print("- watermarked.png, extracted.png, difference_visible.png")
    print("- attacked_*.png, extracted_after_*.png")
    print("- results_no_attack.csv, results_attacks.csv")

