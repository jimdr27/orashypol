import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import dct, idct

def dct2(img):
    return dct(dct(img.T, norm='ortho').T, norm='ortho')

def fft2(img):
    return np.fft.fft2(img)

def energy_curve(spectrum):
    flat = np.abs(spectrum).flatten()
    sorted_flat = np.sort(flat)[::-1]  # Φθίνουσα σειρά
    total_energy = np.sum(sorted_flat ** 2)
    cumulative_energy = np.cumsum(sorted_flat ** 2) / total_energy
    return cumulative_energy

def percentage_indices(cumulative_energy, percentages=[0.5, 0.6, 0.7]):
    return [np.searchsorted(cumulative_energy, p) for p in percentages]

def log_spectrum_display(spectrum, fft_shift=False):
    if fft_shift:
        spectrum = np.fft.fftshift(spectrum)
    magnitude = np.abs(spectrum)
    log_magnitude = np.log1p(magnitude)  # log(1 + |F|)
    return log_magnitude

def plot_energy(cumulative_energy, method):
    plt.plot(cumulative_energy, label=method)
    plt.xlabel('Συντελεστές (σε φθίνουσα ενέργεια)')
    plt.ylabel('Συσσωρευμένη ενέργεια')
    plt.title('Καμπύλη ενέργειας')
    plt.grid(True)

# Εικόνες προς επεξεργασία
images = ['flowers.jpg', 'bridge.tif']

for fname in images:
    img = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (256, 256))  # Για ομοιομορφία

    # --- DCT2 ---
    dct_result = dct2(img.astype(float))
    dct_log = log_spectrum_display(dct_result, fft_shift=False)
    dct_energy = energy_curve(dct_result)
    dct_perc = percentage_indices(dct_energy)

    # --- FFT2 ---
    fft_result = fft2(img.astype(float))
    fft_log = log_spectrum_display(fft_result, fft_shift=True)
    fft_energy = energy_curve(fft_result)
    fft_perc = percentage_indices(fft_energy)

    # --- Εκτύπωση Πληροφοριών ---
    print(f"\nΕικόνα: {fname}")
    print(f"DCT -> Συντελεστές για 50%, 60%, 70% ενέργεια: {dct_perc}")
    print(f"FFT -> Συντελεστές για 50%, 60%, 70% ενέργεια: {fft_perc}")

    # --- Εμφάνιση Φασμάτων ---
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(dct_log, cmap='gray')
    plt.title(f'DCT log spectrum - {fname}')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(fft_log, cmap='gray')
    plt.title(f'FFT log spectrum (shifted) - {fname}')
    plt.axis('off')
    plt.show()

    # --- Καμπύλη Ενέργειας ---
    plt.figure(figsize=(6, 4))
    plot_energy(dct_energy, "DCT")
    plot_energy(fft_energy, "FFT")
    plt.legend()
    plt.title(f"Καμπύλη Ενέργειας - {fname}")
    plt.show()
