import cv2
import numpy as np
import matplotlib.pyplot as plt

def sharpen_image(image):
    """ Εφαρμόζει τελεστή όξυνσης (kernel) στην εικόνα """
    kernel = np.array([[0, -1,  0],
                       [-1, 5, -1],
                       [0, -1,  0]])
    sharpened = cv2.filter2D(image, -1, kernel)
    return sharpened

def compute_mse(original, processed):
    """ Υπολογίζει το μέσο τετραγωνικό σφάλμα (MSE) """
    return np.mean((original.astype(np.float32) - processed.astype(np.float32)) ** 2)

# Ονόματα αρχείων
filenames = ['bridge.tif', 'im1.jpg', 'im2.jpg']

for fname in filenames:
    # Φόρτωση και μετατροπή σε RGB
    img = cv2.imread(fname)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Εφαρμογή όξυνσης
    sharpened_img = sharpen_image(img_rgb)

    # Υπολογισμός MSE
    mse = compute_mse(img_rgb, sharpened_img)

    # Εμφάνιση αποτελεσμάτων
    print(f"\nΕικόνα: {fname}")
    print(f"  MSE (μεταξύ αρχικής και οξυμμένης): {mse:.2f}")

    # Προαιρετική εμφάνιση εικόνων
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.imshow(img_rgb)
    plt.title("Αρχική")
    plt.axis('off')

    plt.subplot(1,2,2)
    plt.imshow(sharpened_img)
    plt.title("Οξυμμένη")
    plt.axis('off')

    plt.tight_layout()
    plt.show()
