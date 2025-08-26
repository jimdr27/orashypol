import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import dct

def custom_hist_equalization(img):
    # Υπολογισμός ιστογράμματος
    hist, bins = np.histogram(img.flatten(), 256, [0,256])
    cdf = hist.cumsum()  # Συσωρευτική κατανομή
    cdf_normalized = cdf * hist.max() / cdf.max()

    # Αποφυγή μηδενικών τιμών
    cdf_m = np.ma.masked_equal(cdf, 0)
    cdf_m = (cdf_m - cdf_m.min()) * 255 / (cdf_m.max() - cdf_m.min())
    cdf_final = np.ma.filled(cdf_m, 0).astype('uint8')

    # Εφαρμογή εξίσωσης
    img_equalized = cdf_final[img]
    return img_equalized, hist, cdf_final

def dct2(img):
    return dct(dct(img.T, norm='ortho').T, norm='ortho')

def plot_histogram(img, title):
    plt.hist(img.flatten(), bins=256, range=(0, 256), color='gray')
    plt.title(title)
    plt.xlabel('Τιμή Εντάσεως')
    plt.ylabel('Συχνότητα')

def plot_dct_spectrum(img, title):
    dct_result = dct2(img.astype(np.float32))
    magnitude = np.log1p(np.abs(dct_result))
    plt.imshow(magnitude, cmap='gray')
    plt.title(title)
    plt.axis('off')

# Αρχεία εικόνων
filenames = ['im1.jpg', 'im2.jpg']

for fname in filenames:
    img = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)

    # Εξίσωση με δικό μας κώδικα
    img_custom_eq, hist_orig, lut = custom_hist_equalization(img)

    # Εξίσωση με OpenCV
    img_cv_eq = cv2.equalizeHist(img)

    # Plotting
    plt.figure(figsize=(14,10))

    # Ιστόγραμμα αρχικής εικόνας
    plt.subplot(3,4,1)
    plot_histogram(img, f'{fname} - Αρχικό Ιστόγραμμα')

    # Ιστόγραμμα μετά custom εξίσωσης
    plt.subplot(3,4,2)
    plot_histogram(img_custom_eq, f'{fname} - Custom Equalized')

    # Ιστόγραμμα μετά OpenCV εξίσωσης
    plt.subplot(3,4,3)
    plot_histogram(img_cv_eq, f'{fname} - OpenCV Equalized')

    # DCT φάσμα αρχικής εικόνας
    plt.subplot(3,4,5)
    plot_dct_spectrum(img, f'{fname} - Αρχικό DCT Φάσμα')

    # DCT φάσμα μετά custom εξίσωσης
    plt.subplot(3,4,6)
    plot_dct_spectrum(img_custom_eq, f'{fname} - Custom Equalized DCT')

    # DCT φάσμα μετά OpenCV εξίσωσης
    plt.subplot(3,4,7)
    plot_dct_spectrum(img_cv_eq, f'{fname} - OpenCV Equalized DCT')

    # Εμφάνιση αρχικών και εξισωμένων εικόνων για σύγκριση
    plt.subplot(3,4,9)
    plt.imshow(img, cmap='gray')
    plt.title(f'{fname} - Αρχική Εικόνα')
    plt.axis('off')

    plt.subplot(3,4,10)
    plt.imshow(img_custom_eq, cmap='gray')
    plt.title(f'{fname} - Custom Equalized')
    plt.axis('off')

    plt.subplot(3,4,11)
    plt.imshow(img_cv_eq, cmap='gray')
    plt.title(f'{fname} - OpenCV Equalized')
    plt.axis('off')

    plt.tight_layout()
    plt.show()
