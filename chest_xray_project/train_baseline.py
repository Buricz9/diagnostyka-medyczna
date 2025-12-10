"""
Trening prostego CNN od zera (Baseline Model)
Ten model będzie punktem odniesienia dla bardziej zaawansowanych modeli
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import json

from config import *
from utils import (ensure_dir, plot_training_history, plot_confusion_matrix,
                   save_classification_report, save_model_metrics)

# Ustaw seed dla powtarzalności
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


def create_data_generators():
    """
    Tworzy generatory danych dla train/val/test z augmentacją
    """
    print("\n📊 Tworzenie generatorów danych...")

    # Generator dla danych treningowych (z augmentacją)
    train_datagen = ImageDataGenerator(
        rescale=1./255,                              # Normalizacja do [0,1]
        rotation_range=AUGMENTATION_CONFIG['rotation_range'],
        width_shift_range=AUGMENTATION_CONFIG['width_shift_range'],
        height_shift_range=AUGMENTATION_CONFIG['height_shift_range'],
        horizontal_flip=AUGMENTATION_CONFIG['horizontal_flip'],
        zoom_range=AUGMENTATION_CONFIG['zoom_range'],
        fill_mode=AUGMENTATION_CONFIG['fill_mode']
    )

    # Generatory dla val/test (tylko normalizacja, bez augmentacji)
    val_test_datagen = ImageDataGenerator(rescale=1./255)

    # Ścieżki do danych
    train_dir = os.path.join(DATA_DIR, 'train')
    val_dir = os.path.join(DATA_DIR, 'val')
    test_dir = os.path.join(DATA_DIR, 'test')

    # Stwórz generatory
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=RANDOM_SEED
    )

    val_generator = val_test_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    test_generator = val_test_datagen.flow_from_directory(
        test_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    print(f"✓ Train samples: {train_generator.samples}")
    print(f"✓ Val samples:   {val_generator.samples}")
    print(f"✓ Test samples:  {test_generator.samples}")

    return train_generator, val_generator, test_generator


def create_baseline_cnn():
    """
    Tworzy prosty model CNN od zera
    Architektura: Conv -> Pool -> Conv -> Pool -> Conv -> Pool -> Dense -> Output
    """
    print("\n🏗️  Budowanie modelu Baseline CNN...")

    model = keras.Sequential([
        # Pierwsza warstwa konwolucyjna
        layers.Conv2D(32, (3, 3), activation='relu',
                     input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Druga warstwa konwolucyjna
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Trzecia warstwa konwolucyjna
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Czwarta warstwa konwolucyjna
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Flatten i warstwy Dense
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),  # Dropout przeciw overfittingowi
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation='softmax')  # Output layer
    ])

    # Kompilacja modelu
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )

    print("\n📋 ARCHITEKTURA MODELU:")
    model.summary()

    return model


def train_model(model, train_gen, val_gen, model_name='baseline_cnn'):
    """
    Trenuje model CNN

    Args:
        model: Model do wytrenowania
        train_gen: Generator danych treningowych
        val_gen: Generator danych walidacyjnych
        model_name: Nazwa modelu (dla zapisywania)

    Returns:
        Historia treningu
    """
    print("\n" + "=" * 70)
    print(f"🚀 ROZPOCZYNAM TRENING: {model_name}")
    print("=" * 70)

    # Folder dla modelu
    model_dir = os.path.join(MODELS_DIR, model_name)
    ensure_dir(model_dir)

    # Callbacki
    callbacks = [
        # Zapisuj najlepszy model
        ModelCheckpoint(
            filepath=os.path.join(model_dir, 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),

        # Early stopping - zatrzymaj jeśli nie ma poprawy
        EarlyStopping(
            monitor='val_loss',
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),

        # Zmniejsz learning rate jeśli stagnacja
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]

    # Trenuj!
    history = model.fit(
        train_gen,
        epochs=EPOCHS_BASELINE,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )

    # Zapisz historię
    history_path = os.path.join(model_dir, 'history.json')
    with open(history_path, 'w') as f:
        # Konwertuj numpy arrays na listy
        history_dict = {key: [float(val) for val in values]
                       for key, values in history.history.items()}
        json.dump(history_dict, f, indent=4)

    print(f"\n✓ Historia treningu zapisana: {history_path}")

    return history


def evaluate_model(model, test_gen, model_name='baseline_cnn'):
    """
    Ewaluuje model na zbiorze testowym

    Args:
        model: Wytrenowany model
        test_gen: Generator danych testowych
        model_name: Nazwa modelu

    Returns:
        Słownik z metrykami
    """
    print("\n" + "=" * 70)
    print(f"📊 EWALUACJA MODELU: {model_name}")
    print("=" * 70)

    # Predykcje
    print("\nGenerowanie predykcji...")
    predictions = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes

    # Metryki
    test_loss, test_acc, test_precision, test_recall = model.evaluate(test_gen, verbose=0)

    metrics = {
        'test_loss': float(test_loss),
        'test_accuracy': float(test_acc),
        'test_precision': float(test_precision),
        'test_recall': float(test_recall),
        'test_f1': float(2 * (test_precision * test_recall) / (test_precision + test_recall + 1e-7))
    }

    print(f"\n📈 WYNIKI NA ZBIORZE TESTOWYM:")
    print(f"  Accuracy:  {metrics['test_accuracy']:.4f}")
    print(f"  Precision: {metrics['test_precision']:.4f}")
    print(f"  Recall:    {metrics['test_recall']:.4f}")
    print(f"  F1-Score:  {metrics['test_f1']:.4f}")
    print(f"  Loss:      {metrics['test_loss']:.4f}")

    # Zapisz wykresy i raporty
    results_dir = os.path.join(RESULTS_DIR, model_name)
    ensure_dir(results_dir)

    # Confusion matrix
    cm_path = os.path.join(results_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_true, y_pred, CLASSES, model_name, cm_path)

    # Classification report
    report_path = os.path.join(results_dir, 'classification_report.txt')
    save_classification_report(y_true, y_pred, CLASSES, model_name, report_path)

    # Zapisz metryki
    metrics_path = os.path.join(results_dir, 'metrics.json')
    save_model_metrics(model_name, metrics, metrics_path)

    return metrics


def main():
    """
    Główna funkcja uruchamiająca trening baseline CNN
    """
    print("\n" + "=" * 70)
    print("🧠 TRENING BASELINE CNN MODEL")
    print("=" * 70)

    # Sprawdź czy dane istnieją
    if not os.path.exists(os.path.join(DATA_DIR, 'train')):
        print("\n❌ Brak danych! Najpierw uruchom: python download_data.py")
        return

    # Upewnij się że foldery istnieją
    ensure_dir(MODELS_DIR)
    ensure_dir(RESULTS_DIR)

    # 1. Stwórz generatory danych
    train_gen, val_gen, test_gen = create_data_generators()

    # 2. Zbuduj model
    model = create_baseline_cnn()

    # 3. Trenuj model
    history = train_model(model, train_gen, val_gen, 'baseline_cnn')

    # 4. Rysuj wykresy treningu
    results_dir = os.path.join(RESULTS_DIR, 'baseline_cnn')
    ensure_dir(results_dir)
    plot_path = os.path.join(results_dir, 'training_history.png')
    plot_training_history(history, 'Baseline CNN', plot_path)

    # 5. Ewaluuj na zbiorze testowym
    evaluate_model(model, test_gen, 'baseline_cnn')

    print("\n" + "=" * 70)
    print("✅ TRENING BASELINE CNN ZAKOŃCZONY!")
    print("=" * 70)
    print(f"\nModel zapisany w: {os.path.join(MODELS_DIR, 'baseline_cnn')}")
    print(f"Wyniki zapisane w: {os.path.join(RESULTS_DIR, 'baseline_cnn')}")
    print("\n✨ Możesz teraz trenować modele transfer learning:")
    print("   python train_transfer.py")


if __name__ == "__main__":
    main()
