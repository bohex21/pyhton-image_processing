# Image Processing UTS - Pipeline Perbaikan Citra & Denoising

Script Python untuk meningkatkan kualitas citra dan menghilangkan berbagai jenis noise menggunakan OpenCV dan NumPy.

## Deskripsi

Script ini menyediakan pipeline pemrosesan citra yang komprehensif untuk:
- **Intensity Enhancement**: Perbaikan intensitas dan kontras citra
- **Gaussian Noise Removal**: Menghilangkan noise Gaussian
- **Salt & Pepper Noise Removal**: Menghilangkan noise garam & lada
- **Poisson Noise Removal**: Menghilangkan noise Poisson (shot noise)
- **Speckle Noise Removal**: Menghilangkan noise speckle

## Requirement

- Python 3.7+
- opencv-python
- numpy

## Instalasi Dependencies

```bash
pip install opencv-python numpy
```

## Penggunaan

Jalankan script dengan perintah:

```bash
python image\ processing\ uts.py
```

atau

```bash
python "image processing uts.py"
```

## File Input yang Diharapkan

Script mencari file-file berikut di direktori yang sama:
- `img_intensity.jpg` - Citra dengan masalah intensitas
- `img_gauss.jpg` - Citra dengan noise Gaussian
- `img_pepper.jpg` - Citra dengan salt & pepper noise
- `img_poisson.jpg` - Citra dengan Poisson noise
- `img_sp.jpg` - Citra dengan speckle noise

## Output

Semua hasil pemrosesan disimpan dalam folder `results/` dengan nama yang deskriptif:

### Untuk Intensity Enhancement:
- `intensity_orig.jpg` - Citra asli
- `intensity_gamma.jpg` - Setelah gamma correction
- `intensity_clahe.jpg` - Setelah CLAHE (Contrast Limited Adaptive Histogram Equalization)
- `intensity_piecewise.jpg` - Setelah piecewise linear contrast stretching
- `intensity_final.jpg` - Hasil akhir dengan unsharp mask

### Untuk Gaussian Noise:
- `gauss_orig.jpg` - Citra asli
- `gauss_nlm.jpg` - Setelah Non-Local Means denoising
- `gauss_bilateral.jpg` - Setelah bilateral filter
- `gauss_final.jpg` - Hasil akhir dengan sharpening

### Untuk Salt & Pepper Noise:
- `pepper_orig.jpg` - Citra asli
- `pepper_median5.jpg` - Setelah median filter
- `pepper_morph.jpg` - Setelah morphological operations
- `pepper_final.jpg` - Hasil akhir dengan CLAHE dan sharpening

### Untuk Poisson Noise:
- `poisson_orig.jpg` - Citra asli
- `poisson_nlm.jpg` - Setelah Non-Local Means denoising
- `poisson_gaussblur.jpg` - Setelah Gaussian blur
- `poisson_final.jpg` - Hasil akhir dengan CLAHE

### Untuk Speckle Noise:
- `sp_orig.jpg` - Citra asli
- `sp_median.jpg` - Setelah median filter
- `sp_bilateral.jpg` - Setelah bilateral filter
- `sp_final.jpg` - Hasil akhir dengan sharpening

## Fungsi-Fungsi Utama

### Intensity Transforms
- **`gamma_correction(img, gamma=1.0)`** - Koreksi gamma untuk menyesuaikan brightness
- **`clahe_color(img, clip=2.0, tile=(8,8))`** - CLAHE pada channel L untuk enhancement kontras lokal
- **`piecewise_linear(img, points)`** - Contrast stretching dengan interpolasi linear
- **`unsharp_mask(img, amount=1.0, ksize=(5,5), sigma=1.0)`** - Sharpening dengan unsharp mask

### Denoising Filters
- **`denoise_nlm_color(img, h=10, ...)`** - Non-Local Means denoising (terbaik untuk Gaussian noise)
- **`denoise_median(img, ksize=3)`** - Median filter (terbaik untuk salt & pepper noise)
- **`denoise_bilateral(img, d=9, ...)`** - Bilateral filter (mempertahankan edge)
- **`denoise_gaussian(img, ksize=(5,5), sigma=1.0)`** - Gaussian blur sederhana
- **`morphological_clean(img, kernel_size=3, operation='open')`** - Operasi morphological (open/close)

### Processing Pipelines
- **`process_intensity_image(path)`** - Pipeline untuk intensity enhancement
- **`process_gauss(path)`** - Pipeline untuk Gaussian noise removal
- **`process_pepper(path)`** - Pipeline untuk salt & pepper noise removal
- **`process_poisson(path)`** - Pipeline untuk Poisson noise removal
- **`process_sp(path)`** - Pipeline untuk speckle noise removal

## Teknik yang Digunakan

1. **Gamma Correction**: Untuk memperbaiki brightness dan midtone
2. **CLAHE**: Adaptive histogram equalization yang terbatas untuk enhancement kontras lokal tanpa over-saturation
3. **Piecewise Linear**: Contrast stretching yang dapat dikustomisasi
4. **Non-Local Means**: Denoising dengan patch matching untuk hasil berkualitas tinggi
5. **Bilateral Filter**: Smoothing yang mempertahankan edge
6. **Median Filter**: Efektif untuk impulsive noise (salt & pepper)
7. **Morphological Operations**: Open/close untuk membersihkan artifact kecil
8. **Unsharp Mask**: Sharpening untuk mengembalikan detail yang hilang saat denoising

## Customization

Anda dapat mengubah parameter untuk setiap fungsi:

```python
# Contoh: Mengubah kekuatan gamma correction
g = gamma_correction(img, gamma=0.6)  # Lebih terang
g = gamma_correction(img, gamma=1.2)  # Lebih gelap

# Contoh: Mengubah kekuatan denoising
nlm = denoise_nlm_color(img, h=15)  # Denoising lebih kuat
nlm = denoise_nlm_color(img, h=5)   # Denoising lebih lemah
```

## Catatan

- Semua citra diproses dalam format BGR (sesuai dengan OpenCV)
- Output disimpan dalam format JPEG dengan kualitas default OpenCV
- Script membuat folder `results/` secara otomatis jika belum ada
- Setiap tahap pemrosesan disimpan untuk tujuan inspeksi dan debugging

## Author
Bohex21/github.com
Created for Image Processing Course (UTS)

## License

Bebas digunakan untuk keperluan akademik
