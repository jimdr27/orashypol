import cv2
import numpy as np
import matplotlib.pyplot as plt

def butterworth_lowpass(shape, cutoff, order):
    P, Q = shape
    u = np.arange(0, P)
    v = np.arange(0, Q)
    U, V = np.meshgrid(u, v, indexing='ij')
    D = np.sqrt((U - P/2)**2 + (V - Q/2)**2)
    # Butterworth low-pass filter
    H = 1 / (1 + (D / cutoff)**(2 * order))
    return H

def homomorphic_filtering(img, cutoff=30, order=1, gammaL=0.5, gammaH=2.0, c=1, eps=1e-6):
    img_log = np.log1p(np.array(img, dtype=np.float32))  # Log transform

    # FFT
    img_fft = np.fft.fft2(img_log)
    img_fft_shift = np.fft.fftshift(img_fft)

    # Δημιουργία Butterworth φίλτρου
    H = butterworth_lowpass(img.shape, cutoff, order)

    # Ομοιομορφικό φίλτρο H'
    H_homo = (gammaH - gammaL) * (1 - H) + gammaL

    # Εφαρμογή φίλτρου
    filtered_fft = H_homo * img_fft_shift

    # Αντίστροφη FFT
    filtered_fft_ishift = np.fft.ifftshift(filtered_fft)
    img_filtered_log = np.fft.ifft2(filtered_fft_ishift)
    img_filtered_log = np.real(img_filtered_log)

    # Αντίστροφη log
    img_filtered = np.expm1(img_filtered_log)

    # Κανονικοποίηση στην περιοχή [0,255]
    img_filtered = np.clip(img_filtered, 0, 255)
    img_filtered = img_filtered.astype(np.uint8)

    return img_filtered, H_homo

# Φόρτωση εικόνας
img = cv2.imread('car.jpg', cv2.IMREAD_GRAYSCALE)

# Εφαρμογή ομοιομορφικού φιλτραρίσματος
filtered_img, H_filter = homomorphic_filtering(img, cutoff=30, order=1)

# Εμφάνιση αποτελεσμάτων
plt.figure(figsize=(12,5))

plt.subplot(1,3,1)
plt.imshow(img, cmap='gray')
plt.title('Αρχική Εικόνα')
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(filtered_img, cmap='gray')
plt.title('Μετά ομοιομορφικού φιλτραρίσματος')
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(H_filter, cmap='gray')
plt.title('Butterworth φίλτρο')
plt.axis('off')

plt.tight_layout()
plt.show()
