"""
Funkcje pomocnicze używane w całym projekcie
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import json
from datetime import datetime

def ensure_dir(directory):
    """
    Sprawdza czy folder istnieje, jeśli nie - tworzy go

    Args:
        directory: Ścieżka do folderu
    """
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"✓ Utworzono folder: {directory}")


def plot_training_history(history, model_name, save_path):
    """
    Rysuje wykresy accuracy i loss z treningu

    Args:
        history: Historia treningu z model.fit()
        model_name: Nazwa modelu (do tytułu)
        save_path: Gdzie zapisać wykres
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title(f'{model_name} - Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title(f'{model_name} - Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Wykres zapisany: {save_path}")


def plot_confusion_matrix(y_true, y_pred, classes, model_name, save_path):
    """
    Rysuje macierz pomyłek (confusion matrix)

    Args:
        y_true: Prawdziwe etykiety
        y_pred: Predykcje modelu
        classes: Nazwy klas
        model_name: Nazwa modelu
        save_path: Gdzie zapisać wykres
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Prawdziwa klasa')
    plt.xlabel('Przewidziana klasa')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Confusion matrix zapisana: {save_path}")


def save_classification_report(y_true, y_pred, classes, model_name, save_path):
    """
    Zapisuje szczegółowy raport klasyfikacji do pliku

    Args:
        y_true: Prawdziwe etykiety
        y_pred: Predykcje modelu
        classes: Nazwy klas
        model_name: Nazwa modelu
        save_path: Gdzie zapisać raport
    """
    report = classification_report(y_true, y_pred,
                                   target_names=classes,
                                   digits=4)

    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(f"Classification Report - {model_name}\n")
        f.write(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")
        f.write(report)

    print(f"✓ Raport klasyfikacji zapisany: {save_path}")
    return report


def save_model_metrics(model_name, metrics_dict, save_path):
    """
    Zapisuje metryki modelu do pliku JSON

    Args:
        model_name: Nazwa modelu
        metrics_dict: Słownik z metrykami
        save_path: Gdzie zapisać
    """
    data = {
        'model_name': model_name,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'metrics': metrics_dict
    }

    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"✓ Metryki zapisane: {save_path}")


def plot_sample_images(data_generator, classes, num_samples=9, save_path=None):
    """
    Wyświetla przykładowe obrazy z każdej klasy

    Args:
        data_generator: Generator danych
        classes: Nazwy klas
        num_samples: Ile obrazów pokazać
        save_path: Opcjonalnie - gdzie zapisać
    """
    # Pobierz jedną paczkę danych
    images, labels = next(data_generator)

    # Wybierz losowe próbki
    indices = np.random.choice(len(images), min(num_samples, len(images)), replace=False)

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    axes = axes.ravel()

    for i, idx in enumerate(indices):
        if i >= num_samples:
            break

        # Normalizuj obraz do zakresu [0, 1]
        img = images[idx]
        if img.max() > 1.0:
            img = img / 255.0

        axes[i].imshow(img)
        class_idx = np.argmax(labels[idx])
        axes[i].set_title(f'Klasa: {classes[class_idx]}', fontsize=12)
        axes[i].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Przykładowe obrazy zapisane: {save_path}")

    plt.close()


def calculate_class_weights(train_generator, num_classes):
    """
    Oblicza wagi klas dla niezbalansowanych danych

    Args:
        train_generator: Generator danych treningowych
        num_classes: Liczba klas

    Returns:
        Słownik z wagami klas
    """
    # Policz ile jest przykładów każdej klasy
    class_counts = np.zeros(num_classes)

    for i in range(len(train_generator)):
        _, labels = train_generator[i]
        class_indices = np.argmax(labels, axis=1)
        for idx in class_indices:
            class_counts[idx] += 1

    # Oblicz wagi (odwrotnie proporcjonalne do częstości)
    total = np.sum(class_counts)
    class_weights = {i: total / (num_classes * count)
                    for i, count in enumerate(class_counts)}

    print("\n📊 Rozkład klas w zbiorze treningowym:")
    for i, count in enumerate(class_counts):
        print(f"   Klasa {i}: {int(count)} próbek (waga: {class_weights[i]:.2f})")

    return class_weights


print("✓ Funkcje pomocnicze załadowane")
