"""
Konfiguracja projektu - wszystkie parametry w jednym miejscu
"""
import os

# ===== ŚCIEŻKI =====
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

# ===== PARAMETRY DANYCH =====
# Klasy w datasecie
CLASSES = ['normal', 'pneumonia', 'tuberculosis']
NUM_CLASSES = len(CLASSES)

# Rozmiar obrazów (standardowy dla większości modeli)
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3

# ===== PARAMETRY TRENINGU =====
# Batch size - ile obrazów naraz (zmniejsz jeśli mało RAM)
BATCH_SIZE = 32

# Liczba epok treningu
EPOCHS_BASELINE = 30      # Dla prostego CNN
EPOCHS_TRANSFER = 20      # Dla transfer learning (szybciej się uczy)

# Learning rate
LEARNING_RATE = 0.0001

# Early stopping - zatrzymaj jeśli nie ma poprawy
PATIENCE = 5

# ===== AUGMENTACJA DANYCH =====
# Parametry dla zwiększenia różnorodności danych treningowych
AUGMENTATION_CONFIG = {
    'rotation_range': 20,           # Obrót ±20 stopni
    'width_shift_range': 0.1,       # Przesunięcie w bok 10%
    'height_shift_range': 0.1,      # Przesunięcie góra-dół 10%
    'horizontal_flip': True,        # Odbicie lustrzane
    'zoom_range': 0.1,              # Zoom ±10%
    'fill_mode': 'nearest'          # Jak wypełnić puste miejsca
}

# ===== MODELE TRANSFER LEARNING =====
# Które pre-trained modele testować
TRANSFER_MODELS = [
    'ResNet50',
    'VGG16',
    'EfficientNetB0',
    'DenseNet121'
]

# ===== RANDOM SEED =====
# Dla powtarzalności wyników
RANDOM_SEED = 42

# ===== KAGGLE DATASET =====
KAGGLE_DATASET = "muhammadrehan00/chest-xray-dataset"

print(f"✓ Konfiguracja załadowana")
print(f"  - Klasy: {CLASSES}")
print(f"  - Rozmiar obrazów: {IMG_HEIGHT}x{IMG_WIDTH}")
print(f"  - Batch size: {BATCH_SIZE}")
