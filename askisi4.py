import cv2
import numpy as np
import matplotlib.pyplot as plt

def add_awgn_noise(image, snr_db):
    """ Προσθέτει AWGN θόρυβο """
    image = image.astype(np.float32) / 255.0
    signal_power = np.mean(image**2)
    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise = np.random.normal(0, np.sqrt(noise_power), image.shape)
    noisy_image = image + noise
    noisy_image = np.clip(noisy_image, 0, 1)
    return (noisy_image * 255).astype(np.uint8)

def sobel_edges(image_gray):
    """ Υπολογισμός ακμών με τελεστή Sobel """
    grad_x = cv2.Sobel(image_gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image_gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return magnitude

def non_max_suppression(grad_mag, grad_x, grad_y):
    """ Εφαρμογή NMS (απλή έκδοση) """
    angle = np.arctan2(grad_y, grad_x) * 180 / np.pi
    angle[angle < 0] += 180

    nms = np.zeros_like(grad_mag)
    h, w = grad_mag.shape

    for i in range(1, h-1):
        for j in range(1, w-1):
            try:
                q = 255
                r = 255

                angle_deg = angle[i, j]

                if (0 <= angle_deg < 22.5) or (157.5 <= angle_deg <= 180):
                    q = grad_mag[i, j+1]
                    r = grad_mag[i, j-1]
                elif (22.5 <= angle_deg < 67.5):
                    q = grad_mag[i+1, j-1]
                    r = grad_mag[i-1, j+1]
                elif (67.5 <= angle_deg < 112.5):
                    q = grad_mag[i+1, j]
                    r = grad_mag[i-1, j]
                elif (112.5 <= angle_deg < 157.5):
                    q = grad_mag[i-1, j-1]
                    r = grad_mag[i+1, j+1]

                if (grad_mag[i, j] >= q) and (grad_mag[i, j] >= r):
                    nms[i, j] = grad_mag[i, j]
                else:
                    nms[i, j] = 0

            except IndexError as e:
                pass
    return nms

# Λίστα αρχείων
filenames = ['flowers.jpg', 'bridge.tif', 'car.jpg']

for fname in filenames:
    img = cv2.imread(fname)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Αρχική εικόνα με Sobel ---
    sobel_original = sobel_edges(img_gray)

    # --- Προσθήκη AWGN με SNR = 15 dB ---
    noisy_img = add_awgn_noise(img, 15)
    noisy_gray = cv2.cvtColor(noisy_img, cv2.COLOR_BGR2GRAY)

    grad_x = cv2.Sobel(noisy_gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(noisy_gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_noisy = cv2.magnitude(grad_x, grad_y)

    # --- Εφαρμογή NMS ---
    sobel_nms = non_max_suppression(sobel_noisy, grad_x, grad_y)

    # --- Εμφάνιση ---
    print(f"\nΑποτελέσματα για: {fname}")
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.imshow(sobel_original, cmap='gray')
    plt.title('Sobel (αρχική)')
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.imshow(sobel_noisy, cmap='gray')
    plt.title('Sobel (με θόρυβο)')
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.imshow(sobel_nms, cmap='gray')
    plt.title('Sobel + NMS')
    plt.axis('off')
    plt.show()
