"""
Trening modeli Transfer Learning
Używamy pre-trained modeli (ResNet, VGG, EfficientNet, DenseNet)
wytrenowanych na ImageNet i dostrajamy je do naszego zadania
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import (
    ResNet50, VGG16, EfficientNetB0, DenseNet121
)
import json

from config import *
from utils import (ensure_dir, plot_training_history, plot_confusion_matrix,
                   save_classification_report, save_model_metrics)

# Ustaw seed dla powtarzalności
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


def create_data_generators():
    """
    Tworzy generatory danych (identyczne jak w baseline)
    """
    print("\n📊 Tworzenie generatorów danych...")

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=AUGMENTATION_CONFIG['rotation_range'],
        width_shift_range=AUGMENTATION_CONFIG['width_shift_range'],
        height_shift_range=AUGMENTATION_CONFIG['height_shift_range'],
        horizontal_flip=AUGMENTATION_CONFIG['horizontal_flip'],
        zoom_range=AUGMENTATION_CONFIG['zoom_range'],
        fill_mode=AUGMENTATION_CONFIG['fill_mode']
    )

    val_test_datagen = ImageDataGenerator(rescale=1./255)

    train_dir = os.path.join(DATA_DIR, 'train')
    val_dir = os.path.join(DATA_DIR, 'val')
    test_dir = os.path.join(DATA_DIR, 'test')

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


def create_transfer_model(base_model_name):
    """
    Tworzy model transfer learning z wybranym base model

    Args:
        base_model_name: Nazwa modelu ('ResNet50', 'VGG16', 'EfficientNetB0', 'DenseNet121')

    Returns:
        Model Keras
    """
    print(f"\n🏗️  Budowanie modelu: {base_model_name}")

    # Wybierz odpowiedni pre-trained model
    base_models = {
        'ResNet50': ResNet50,
        'VGG16': VGG16,
        'EfficientNetB0': EfficientNetB0,
        'DenseNet121': DenseNet121
    }

    if base_model_name not in base_models:
        raise ValueError(f"Nieznany model: {base_model_name}")

    # Załaduj base model (bez top layer, z wagami z ImageNet)
    base_model = base_models[base_model_name](
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
    )

    # Zamroź warstwy base model (nie trenujemy ich na początku)
    base_model.trainable = False

    print(f"✓ Załadowano {base_model_name} (warstwy zamrożone)")

    # Zbuduj kompletny model
    inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    x = base_model(inputs, training=False)  # Base model w trybie inference
    x = layers.GlobalAveragePooling2D()(x)   # Zamień feature maps na wektor
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = keras.Model(inputs, outputs)

    # Kompilacja
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )

    print(f"\n📋 Model ma {len(model.trainable_variables)} trenowalnych parametrów")

    return model


def train_model(model, train_gen, val_gen, model_name):
    """
    Trenuje model transfer learning

    Args:
        model: Model do wytrenowania
        train_gen: Generator danych treningowych
        val_gen: Generator danych walidacyjnych
        model_name: Nazwa modelu

    Returns:
        Historia treningu
    """
    print("\n" + "=" * 70)
    print(f"🚀 ROZPOCZYNAM TRENING: {model_name}")
    print("=" * 70)

    model_dir = os.path.join(MODELS_DIR, model_name.lower())
    ensure_dir(model_dir)

    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(model_dir, 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]

    history = model.fit(
        train_gen,
        epochs=EPOCHS_TRANSFER,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )

    # Zapisz historię
    history_path = os.path.join(model_dir, 'history.json')
    with open(history_path, 'w') as f:
        history_dict = {key: [float(val) for val in values]
                       for key, values in history.history.items()}
        json.dump(history_dict, f, indent=4)

    print(f"\n✓ Historia treningu zapisana: {history_path}")

    return history


def evaluate_model(model, test_gen, model_name):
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

    print("\nGenerowanie predykcji...")
    predictions = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes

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

    results_dir = os.path.join(RESULTS_DIR, model_name.lower())
    ensure_dir(results_dir)

    cm_path = os.path.join(results_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_true, y_pred, CLASSES, model_name, cm_path)

    report_path = os.path.join(results_dir, 'classification_report.txt')
    save_classification_report(y_true, y_pred, CLASSES, model_name, report_path)

    metrics_path = os.path.join(results_dir, 'metrics.json')
    save_model_metrics(model_name, metrics, metrics_path)

    return metrics


def train_single_model(base_model_name, train_gen, val_gen, test_gen):
    """
    Trenuje jeden model transfer learning

    Args:
        base_model_name: Nazwa base model
        train_gen, val_gen, test_gen: Generatory danych

    Returns:
        Słownik z metrykami
    """
    print("\n" + "=" * 70)
    print(f"🎯 MODEL: {base_model_name}")
    print("=" * 70)

    # Zbuduj model
    model = create_transfer_model(base_model_name)

    # Trenuj
    history = train_model(model, train_gen, val_gen, base_model_name)

    # Rysuj wykresy
    results_dir = os.path.join(RESULTS_DIR, base_model_name.lower())
    ensure_dir(results_dir)
    plot_path = os.path.join(results_dir, 'training_history.png')
    plot_training_history(history, base_model_name, plot_path)

    # Ewaluuj
    metrics = evaluate_model(model, test_gen, base_model_name)

    return metrics


def main():
    """
    Główna funkcja - trenuje wszystkie modele transfer learning
    """
    print("\n" + "=" * 70)
    print("🚀 TRENING TRANSFER LEARNING MODELS")
    print("=" * 70)

    # Sprawdź dane
    if not os.path.exists(os.path.join(DATA_DIR, 'train')):
        print("\n❌ Brak danych! Najpierw uruchom: python download_data.py")
        return

    ensure_dir(MODELS_DIR)
    ensure_dir(RESULTS_DIR)

    # Stwórz generatory raz na początku
    train_gen, val_gen, test_gen = create_data_generators()

    # Przechowuj metryki wszystkich modeli
    all_metrics = {}

    # Trenuj każdy model z konfiguracji
    for model_name in TRANSFER_MODELS:
        try:
            print(f"\n\n{'='*70}")
            print(f"Rozpoczynam trening: {model_name}")
            print(f"{'='*70}\n")

            metrics = train_single_model(model_name, train_gen, val_gen, test_gen)
            all_metrics[model_name] = metrics

            print(f"\n✅ {model_name} - GOTOWE!")

        except Exception as e:
            print(f"\n❌ Błąd podczas treningu {model_name}: {e}")
            continue

    # Zapisz podsumowanie wszystkich modeli
    summary_path = os.path.join(RESULTS_DIR, 'all_models_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_metrics, f, indent=4)

    print("\n" + "=" * 70)
    print("✅ WSZYSTKIE MODELE WYTRENOWANE!")
    print("=" * 70)

    # Pokaż podsumowanie
    print("\n📊 PODSUMOWANIE WYNIKÓW:")
    print("-" * 70)
    print(f"{'Model':<20} {'Accuracy':<12} {'F1-Score':<12}")
    print("-" * 70)

    for model_name, metrics in all_metrics.items():
        acc = metrics['test_accuracy']
        f1 = metrics['test_f1']
        print(f"{model_name:<20} {acc:<12.4f} {f1:<12.4f}")

    print("-" * 70)

    # Znajdź najlepszy model
    best_model = max(all_metrics.items(), key=lambda x: x[1]['test_accuracy'])
    print(f"\n🏆 NAJLEPSZY MODEL: {best_model[0]}")
    print(f"   Accuracy: {best_model[1]['test_accuracy']:.4f}")
    print(f"   F1-Score: {best_model[1]['test_f1']:.4f}")

    print(f"\n✨ Wszystkie wyniki zapisane w: {RESULTS_DIR}")
    print("✨ Możesz teraz uruchomić: python evaluate.py (aby porównać wszystkie modele)")


if __name__ == "__main__":
    main()
