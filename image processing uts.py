import os
import cv2
import numpy as np

#!/usr/bin/env python3
"""
enhance_and_denoise.py

Pipeline perbaikan intensitas dan perbaikan noise untuk:
- img_intensity.jpg  (intensity enhancement)
- img_gauss.jpg      (Gaussian noise)
- img_pepper.jpg     (salt & pepper)
- img_poisson.jpg    (Poisson)
- img_sp.jpg         (speckle / salt-pepper-like)

Usage:
    python enhance_and_denoise.py
Output:
    Menyimpan file hasil di folder 'results' dengan nama yang sesuai.
"""

os.makedirs("results", exist_ok=True)

def save(name, img):
    path = os.path.join("results", name)
    cv2.imwrite(path, img)
    print("Saved:", path)

# -------------------------
# Utility intensity transforms
# -------------------------
def gamma_correction(img, gamma=1.0):
    inv = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv) * 255 for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(img, table)

def clahe_color(img, clip=2.0, tile=(8,8)):
    # apply CLAHE on L channel in LAB color space to preserve color balance
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def piecewise_linear(img, points):
    """points: list of [x_in, x_out] e.g. [[0,0],[64,50],[128,200],[255,255]]"""
    xp = [p[0] for p in points]
    fp = [p[1] for p in points]
    table = np.interp(np.arange(256), xp, fp).astype('uint8')
    if len(img.shape) == 2:
        return cv2.LUT(img, table)
    else:
        # apply per channel
        chans = cv2.split(img)
        chans = [cv2.LUT(c, table) for c in chans]
        return cv2.merge(chans)

def unsharp_mask(img, amount=1.0, ksize=(5,5), sigma=1.0):
    blurred = cv2.GaussianBlur(img, ksize, sigma)
    usm = cv2.addWeighted(img, 1+amount, blurred, -amount, 0)
    return usm

# -------------------------
# Denoising filters (combinations)
# -------------------------
def denoise_nlm_color(img, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21):
    return cv2.fastNlMeansDenoisingColored(img, None, h, hColor, templateWindowSize, searchWindowSize)

def denoise_median(img, ksize=3):
    return cv2.medianBlur(img, ksize)

def denoise_bilateral(img, d=9, sigmaColor=75, sigmaSpace=75):
    return cv2.bilateralFilter(img, d, sigmaColor, sigmaSpace)

def denoise_gaussian(img, ksize=(5,5), sigma=1.0):
    return cv2.GaussianBlur(img, ksize, sigma)

def morphological_clean(img, kernel_size=3, operation='open'):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    if operation == 'open':
        return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    if operation == 'close':
        return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    return img

# -------------------------
# Pipelines for each image
# -------------------------
def process_intensity_image(path="img_intensity.jpg"):
    img = cv2.imread(path)
    if img is None:
        print("File not found:", path); return
    save("intensity_orig.jpg", img)

    # 1) Gamma correction (brighten shadows / adjust midtones)
    g = gamma_correction(img, gamma=0.8)  # 0.6-1.2 coba-coba; 0.8 sering baik
    save("intensity_gamma.jpg", g)

    # 2) CLAHE on L channel to enhance local contrast
    c = clahe_color(g, clip=2.5, tile=(8,8))
    save("intensity_clahe.jpg", c)

    # 3) Piecewise linear contrast stretching (disambungsambung)
    # contoh titik: tebalkan midtones, ringan highlight
    points = [[0,0],[50,30],[110,180],[200,240],[255,255]]
    p = piecewise_linear(c, points)
    save("intensity_piecewise.jpg", p)

    # 4) Unsharp mask (ringan) to improve perceived sharpness
    final = unsharp_mask(p, amount=0.6, ksize=(5,5), sigma=1.0)
    save("intensity_final.jpg", final)

def process_gauss(path="img_gauss.jpg"):
    img = cv2.imread(path)
    if img is None:
        print("File not found:", path); return
    save("gauss_orig.jpg", img)

    # 1) Non-local Means (color) to reduce Gaussian noise while preserving edges
    nlm = denoise_nlm_color(img, h=10, hColor=12, templateWindowSize=7, searchWindowSize=21)
    save("gauss_nlm.jpg", nlm)

    # 2) Bilateral filter to smooth while keeping edges
    b = denoise_bilateral(nlm, d=9, sigmaColor=75, sigmaSpace=75)
    save("gauss_bilateral.jpg", b)

    # 3) Small unsharp mask to restore detail lost by denoising
    final = unsharp_mask(b, amount=0.4, ksize=(5,5), sigma=1.0)
    save("gauss_final.jpg", final)

def process_pepper(path="img_pepper.jpg"):
    img = cv2.imread(path)
    if img is None:
        print("File not found:", path); return
    save("pepper_orig.jpg", img)

    # Salt & pepper noise -> median filter best
    m = denoise_median(img, ksize=5)  # 3-7; 5 sering baik compromise
    save("pepper_median5.jpg", m)

    # Morphological open to remove small white specks and close to fill small black holes
    mo = morphological_clean(m, kernel_size=3, operation='open')
    mc = morphological_clean(mo, kernel_size=3, operation='close')
    save("pepper_morph.jpg", mc)

    # Slight sharpening and CLAHE to improve contrast
    c = clahe_color(mc, clip=2.0, tile=(8,8))
    final = unsharp_mask(c, amount=0.5)
    save("pepper_final.jpg", final)

def process_poisson(path="img_poisson.jpg"):
    img = cv2.imread(path)
    if img is None:
        print("File not found:", path); return
    save("poisson_orig.jpg", img)

    # Poisson (shot) noise often benefits from NL-means and slight Gaussian smoothing
    nlm = denoise_nlm_color(img, h=8, hColor=10, templateWindowSize=7, searchWindowSize=21)
    save("poisson_nlm.jpg", nlm)

    g = denoise_gaussian(nlm, ksize=(3,3), sigma=0.8)
    save("poisson_gaussblur.jpg", g)

    # Contrast enhance a bit
    final = clahe_color(g, clip=1.8, tile=(8,8))
    save("poisson_final.jpg", final)

def process_sp(path="img_sp.jpg"):
    img = cv2.imread(path)
    if img is None:
        print("File not found:", path); return
    save("sp_orig.jpg", img)

    # If speckle (multiplicative) or salt-pepper-like: combine median + bilateral
    m = denoise_median(img, ksize=5)
    save("sp_median.jpg", m)
    b = denoise_bilateral(m, d=9, sigmaColor=50, sigmaSpace=50)
    save("sp_bilateral.jpg", b)

    # small unsharp mask to recover edges
    final = unsharp_mask(b, amount=0.5)
    save("sp_final.jpg", final)

if __name__ == "__main__":
    # proses semua file
    process_intensity_image("img_intensity.jpg")
    process_gauss("img_gauss.jpg")
    process_pepper("img_pepper.jpg")
    process_poisson("img_poisson.jpg")
    process_sp("img_sp.jpg")
    print("Selesai. Lihat folder 'results' untuk keluaran.")