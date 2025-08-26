import cv2
import numpy as np
import matplotlib.pyplot as plt

def add_awgn_noise(image, snr_db):
    """ Προσθέτει AWGN θόρυβο σε εικόνα με δοσμένο SNR σε dB """
    image = image.astype(np.float32) / 255.0
    signal_power = np.mean(image**2)
    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise = np.random.normal(0, np.sqrt(noise_power), image.shape)
    noisy_image = image + noise
    noisy_image = np.clip(noisy_image, 0, 1)
    return (noisy_image * 255).astype(np.uint8)

def mean_filter(image, ksize):
    """ Εφαρμόζει φίλτρο μεσαίου όρου """
    return cv2.blur(image, (ksize, ksize))

def compute_mse(original, processed):
    """ Υπολογίζει το μέσο τετραγωνικό σφάλμα (MSE) """
    return np.mean((original.astype(np.float32) - processed.astype(np.float32)) ** 2)

# Διαβάζουμε την αρχική εικόνα
original_img = cv2.imread('flowers.jpg')
original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

snrs = [10, 15, 18]
ksizes = [5, 7, 9]

for snr in snrs:
    noisy_img = add_awgn_noise(original_img, snr)
    print(f"\nSNR: {snr} dB")
    for k in ksizes:
        filtered_img = mean_filter(noisy_img, k)
        mse = compute_mse(original_img, filtered_img)
        print(f"  Μέγεθος φίλτρου {k}x{k} - MSE: {mse:.2f}")
