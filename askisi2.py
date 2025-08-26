import cv2
import numpy as np
import matplotlib.pyplot as plt

def add_salt_pepper_noise(image, prob):
    """ Προσθέτει salt & pepper noise με πιθανότητα prob """
    noisy = image.copy()
    total_pixels = image.size // image.shape[2]  # αριθμός εικονοστοιχείων

    # salt noise
    num_salt = int(prob * total_pixels / 2)
    coords = [np.random.randint(0, i - 1, num_salt) for i in image.shape[:2]]
    noisy[coords[0], coords[1]] = 255

    # pepper noise
    num_pepper = int(prob * total_pixels / 2)
    coords = [np.random.randint(0, i - 1, num_pepper) for i in image.shape[:2]]
    noisy[coords[0], coords[1]] = 0

    return noisy

def compute_mse(original, processed):
    """ Υπολογισμός MSE """
    return np.mean((original.astype(np.float32) - processed.astype(np.float32)) ** 2)

# Φόρτωση εικόνας
original_img = cv2.imread('flowers.jpg')
original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

probs = [0.10, 0.20, 0.25]
ksizes = [5, 7]

for p in probs:
    noisy_img = add_salt_pepper_noise(original_img, p)
    print(f"\nΠιθανότητα θορύβου: {int(p * 100)}%")
    for k in ksizes:
        denoised_img = cv2.medianBlur(noisy_img, k)
        mse = compute_mse(original_img, denoised_img)
        print(f"  Median filter {k}x{k} - MSE: {mse:.2f}")
