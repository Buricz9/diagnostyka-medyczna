"""
Skrypt do pobierania danych z Kaggle
Uruchom ten skrypt jako pierwszy!
"""
import os
import shutil
import kagglehub
from config import DATA_DIR, KAGGLE_DATASET
from utils import ensure_dir

def download_dataset():
    """
    Pobiera dataset z Kaggle i kopiuje do folderu data/
    """
    print("=" * 70)
    print("🔽 POBIERANIE DANYCH Z KAGGLE")
    print("=" * 70)

    # Upewnij się że folder data/ istnieje
    ensure_dir(DATA_DIR)

    # Sprawdź czy dane już są pobrane
    train_dir = os.path.join(DATA_DIR, 'train')
    if os.path.exists(train_dir) and len(os.listdir(train_dir)) > 0:
        print("\n⚠️  Dane już istnieją w folderze data/")
        response = input("Czy chcesz pobrać ponownie? (t/n): ")
        if response.lower() != 't':
            print("✓ Używam istniejących danych")
            return True

    print(f"\n📦 Pobieranie datasetu: {KAGGLE_DATASET}")
    print("To może chwilę potrwać (dataset ma ~3.27 GB)...\n")

    try:
        # Pobierz dataset
        path = kagglehub.dataset_download(KAGGLE_DATASET)
        print(f"\n✓ Dataset pobrany do: {path}")

        # Znajdź foldery train/val/test w pobranym datasecie
        # Struktura może być różna, szukamy folderów
        dataset_root = path

        # Sprawdź czy są podfoldery train/val/test
        potential_dirs = ['train', 'val', 'test']
        found_structure = all(
            os.path.exists(os.path.join(dataset_root, d))
            for d in potential_dirs
        )

        if not found_structure:
            # Może być w podfolderze
            subdirs = [d for d in os.listdir(dataset_root)
                      if os.path.isdir(os.path.join(dataset_root, d))]
            if subdirs:
                dataset_root = os.path.join(dataset_root, subdirs[0])

        # Kopiuj dane do naszego folderu data/
        print(f"\n📁 Kopiowanie danych do {DATA_DIR}...")

        for split in ['train', 'val', 'test']:
            src = os.path.join(dataset_root, split)
            dst = os.path.join(DATA_DIR, split)

            if os.path.exists(src):
                if os.path.exists(dst):
                    shutil.rmtree(dst)  # Usuń stary folder
                shutil.copytree(src, dst)
                print(f"  ✓ {split}/ skopiowane")
            else:
                print(f"  ⚠️  Nie znaleziono folderu {split}/")

        print("\n" + "=" * 70)
        print("✅ DANE POBRANE I GOTOWE DO UŻYCIA!")
        print("=" * 70)

        # Pokaż strukturę
        print_data_structure()

        return True

    except Exception as e:
        print(f"\n❌ Błąd podczas pobierania danych: {e}")
        print("\nSprawdź czy:")
        print("1. Masz zainstalowany kagglehub: pip install kagglehub")
        print("2. Masz skonfigurowane Kaggle API credentials")
        print("3. Masz połączenie z internetem")
        return False


def print_data_structure():
    """
    Wyświetla strukturę pobranych danych
    """
    print("\n📊 STRUKTURA DANYCH:")
    print("-" * 70)

    total_images = 0

    for split in ['train', 'val', 'test']:
        split_path = os.path.join(DATA_DIR, split)

        if not os.path.exists(split_path):
            print(f"\n⚠️  {split}/ - NIE ZNALEZIONO")
            continue

        print(f"\n📂 {split}/")

        split_total = 0
        classes = sorted(os.listdir(split_path))

        for class_name in classes:
            class_path = os.path.join(split_path, class_name)

            if os.path.isdir(class_path):
                num_images = len([f for f in os.listdir(class_path)
                                 if f.endswith(('.jpg', '.jpeg', '.png'))])
                print(f"   └─ {class_name:15s} : {num_images:5d} obrazów")
                split_total += num_images

        print(f"   {'RAZEM':15s} : {split_total:5d} obrazów")
        total_images += split_total

    print("-" * 70)
    print(f"WSZYSTKICH OBRAZÓW: {total_images}")
    print("-" * 70)


if __name__ == "__main__":
    success = download_dataset()

    if success:
        print("\n✨ Możesz teraz uruchomić: python eda.py")
    else:
        print("\n❌ Napraw błędy i spróbuj ponownie")
