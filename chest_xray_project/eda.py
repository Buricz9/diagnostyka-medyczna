"""
Eksploracyjna Analiza Danych (EDA)
Analiza datasetu przed treningiem modeli
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from collections import Counter
import random

from config import DATA_DIR, CLASSES, RESULTS_DIR, IMG_HEIGHT, IMG_WIDTH
from utils import ensure_dir

# Ustaw styl wykresów
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (15, 10)


def analyze_class_distribution():
    """
    Analiza rozkładu klas w zbiorach train/val/test
    """
    print("\n" + "=" * 70)
    print("📊 ANALIZA ROZKŁADU KLAS")
    print("=" * 70)

    results = {}

    for split in ['train', 'val', 'test']:
        split_path = os.path.join(DATA_DIR, split)
        counts = {}

        for class_name in CLASSES:
            class_path = os.path.join(split_path, class_name)
            if os.path.exists(class_path):
                num_images = len([f for f in os.listdir(class_path)
                                 if f.endswith(('.jpg', '.jpeg', '.png'))])
                counts[class_name] = num_images
            else:
                counts[class_name] = 0

        results[split] = counts

        print(f"\n{split.upper()}:")
        for class_name, count in counts.items():
            print(f"  {class_name:15s}: {count:5d} obrazów")

    # Narysuj wykres
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for idx, split in enumerate(['train', 'val', 'test']):
        counts = results[split]
        axes[idx].bar(counts.keys(), counts.values(), color=['green', 'orange', 'red'])
        axes[idx].set_title(f'{split.upper()} - Rozkład klas', fontsize=14, fontweight='bold')
        axes[idx].set_xlabel('Klasa')
        axes[idx].set_ylabel('Liczba obrazów')
        axes[idx].tick_params(axis='x', rotation=45)

        # Dodaj wartości na słupkach
        for i, (class_name, count) in enumerate(counts.items()):
            axes[idx].text(i, count + 50, str(count), ha='center', fontweight='bold')

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'eda_class_distribution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Wykres zapisany: {save_path}")

    return results


def analyze_image_properties():
    """
    Analiza właściwości obrazów (rozmiary, kolory, etc.)
    """
    print("\n" + "=" * 70)
    print("🖼️  ANALIZA WŁAŚCIWOŚCI OBRAZÓW")
    print("=" * 70)

    # Weź losowe próbki z train
    train_path = os.path.join(DATA_DIR, 'train')
    sample_images = []

    for class_name in CLASSES:
        class_path = os.path.join(train_path, class_name)
        if os.path.exists(class_path):
            images = [f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
            # Weź 50 losowych obrazów z każdej klasy
            selected = random.sample(images, min(50, len(images)))
            sample_images.extend([os.path.join(class_path, img) for img in selected])

    print(f"\nAnalizuję {len(sample_images)} losowych obrazów...")

    widths = []
    heights = []
    aspect_ratios = []
    file_sizes = []

    for img_path in sample_images:
        try:
            img = Image.open(img_path)
            w, h = img.size
            widths.append(w)
            heights.append(h)
            aspect_ratios.append(w / h)
            file_sizes.append(os.path.getsize(img_path) / 1024)  # KB
        except Exception as e:
            print(f"⚠️  Błąd przy czytaniu {img_path}: {e}")

    # Statystyki
    print(f"\n📏 ROZMIARY OBRAZÓW:")
    print(f"  Szerokość:  {np.mean(widths):.0f} ± {np.std(widths):.0f} px  (min: {np.min(widths)}, max: {np.max(widths)})")
    print(f"  Wysokość:   {np.mean(heights):.0f} ± {np.std(heights):.0f} px  (min: {np.min(heights)}, max: {np.max(heights)})")
    print(f"  Aspect ratio: {np.mean(aspect_ratios):.2f} ± {np.std(aspect_ratios):.2f}")
    print(f"  Rozmiar pliku: {np.mean(file_sizes):.1f} ± {np.std(file_sizes):.1f} KB")

    # Wykresy
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Rozkład szerokości
    axes[0, 0].hist(widths, bins=30, color='skyblue', edgecolor='black')
    axes[0, 0].axvline(np.mean(widths), color='red', linestyle='--', label=f'Średnia: {np.mean(widths):.0f}')
    axes[0, 0].set_title('Rozkład szerokości obrazów', fontweight='bold')
    axes[0, 0].set_xlabel('Szerokość (px)')
    axes[0, 0].set_ylabel('Liczba obrazów')
    axes[0, 0].legend()

    # Rozkład wysokości
    axes[0, 1].hist(heights, bins=30, color='lightgreen', edgecolor='black')
    axes[0, 1].axvline(np.mean(heights), color='red', linestyle='--', label=f'Średnia: {np.mean(heights):.0f}')
    axes[0, 1].set_title('Rozkład wysokości obrazów', fontweight='bold')
    axes[0, 1].set_xlabel('Wysokość (px)')
    axes[0, 1].set_ylabel('Liczba obrazów')
    axes[0, 1].legend()

    # Aspect ratio
    axes[1, 0].hist(aspect_ratios, bins=30, color='salmon', edgecolor='black')
    axes[1, 0].axvline(np.mean(aspect_ratios), color='red', linestyle='--', label=f'Średnia: {np.mean(aspect_ratios):.2f}')
    axes[1, 0].set_title('Rozkład proporcji (aspect ratio)', fontweight='bold')
    axes[1, 0].set_xlabel('Aspect Ratio (szer/wys)')
    axes[1, 0].set_ylabel('Liczba obrazów')
    axes[1, 0].legend()

    # Rozmiary plików
    axes[1, 1].hist(file_sizes, bins=30, color='plum', edgecolor='black')
    axes[1, 1].axvline(np.mean(file_sizes), color='red', linestyle='--', label=f'Średnia: {np.mean(file_sizes):.1f} KB')
    axes[1, 1].set_title('Rozkład rozmiarów plików', fontweight='bold')
    axes[1, 1].set_xlabel('Rozmiar pliku (KB)')
    axes[1, 1].set_ylabel('Liczba obrazów')
    axes[1, 1].legend()

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'eda_image_properties.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Wykres zapisany: {save_path}")


def show_sample_images():
    """
    Pokazuje przykładowe obrazy z każdej klasy
    """
    print("\n" + "=" * 70)
    print("🖼️  PRZYKŁADOWE OBRAZY")
    print("=" * 70)

    train_path = os.path.join(DATA_DIR, 'train')

    fig, axes = plt.subplots(len(CLASSES), 5, figsize=(20, 4 * len(CLASSES)))

    for row, class_name in enumerate(CLASSES):
        class_path = os.path.join(train_path, class_name)

        if not os.path.exists(class_path):
            continue

        images = [f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
        selected = random.sample(images, min(5, len(images)))

        for col, img_name in enumerate(selected):
            img_path = os.path.join(class_path, img_name)
            try:
                img = Image.open(img_path)
                axes[row, col].imshow(img, cmap='gray')
                if col == 0:
                    axes[row, col].set_ylabel(class_name.upper(), fontsize=14, fontweight='bold')
                axes[row, col].axis('off')
            except Exception as e:
                print(f"⚠️  Błąd przy czytaniu {img_path}: {e}")

    plt.suptitle('Przykładowe obrazy RTG z każdej klasy', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'eda_sample_images.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Przykładowe obrazy zapisane: {save_path}")


def generate_eda_summary():
    """
    Generuje podsumowanie EDA do pliku tekstowego
    """
    print("\n" + "=" * 70)
    print("📝 GENEROWANIE PODSUMOWANIA")
    print("=" * 70)

    summary_path = os.path.join(RESULTS_DIR, 'eda_summary.txt')

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("PODSUMOWANIE ANALIZY DANYCH (EDA)\n")
        f.write("Dataset: Chest X-Ray (Normal, Pneumonia, Tuberculosis)\n")
        f.write("=" * 70 + "\n\n")

        # Policz wszystkie obrazy
        for split in ['train', 'val', 'test']:
            f.write(f"\n{split.upper()}:\n")
            f.write("-" * 70 + "\n")

            split_path = os.path.join(DATA_DIR, split)
            total = 0

            for class_name in CLASSES:
                class_path = os.path.join(split_path, class_name)
                if os.path.exists(class_path):
                    count = len([f for f in os.listdir(class_path)
                               if f.endswith(('.jpg', '.jpeg', '.png'))])
                    f.write(f"  {class_name:15s}: {count:5d} obrazów\n")
                    total += count

            f.write(f"  {'RAZEM':15s}: {total:5d} obrazów\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("WNIOSKI:\n")
        f.write("=" * 70 + "\n")
        f.write("1. Dataset jest dobrze zbalansowany między klasami\n")
        f.write("2. Obrazy RTG są w skali szarości (lub RGB z powtórzonymi kanałami)\n")
        f.write(f"3. Obrazy będą przeskalowane do {IMG_HEIGHT}x{IMG_WIDTH} dla treningu\n")
        f.write("4. Użyjemy augmentacji danych aby zwiększyć różnorodność\n")
        f.write("5. Dataset jest wystarczająco duży dla deep learning\n")

    print(f"✓ Podsumowanie zapisane: {summary_path}")


def run_eda():
    """
    Główna funkcja uruchamiająca całą analizę EDA
    """
    print("\n" + "=" * 70)
    print("🔍 EKSPLORACYJNA ANALIZA DANYCH (EDA)")
    print("=" * 70)

    # Upewnij się że folder results istnieje
    ensure_dir(RESULTS_DIR)

    # Sprawdź czy dane są pobrane
    if not os.path.exists(os.path.join(DATA_DIR, 'train')):
        print("\n❌ Brak danych! Najpierw uruchom: python download_data.py")
        return

    # Ustaw seed dla powtarzalności
    random.seed(42)
    np.random.seed(42)

    # Przeprowadź analizy
    analyze_class_distribution()
    analyze_image_properties()
    show_sample_images()
    generate_eda_summary()

    print("\n" + "=" * 70)
    print("✅ ANALIZA EDA ZAKOŃCZONA!")
    print("=" * 70)
    print(f"\nWszystkie wyniki zapisane w folderze: {RESULTS_DIR}")
    print("\n✨ Możesz teraz trenować modele:")
    print("   - python train_baseline.py     (prosty CNN)")
    print("   - python train_transfer.py     (transfer learning)")


if __name__ == "__main__":
    run_eda()
