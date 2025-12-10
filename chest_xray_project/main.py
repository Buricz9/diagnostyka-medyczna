"""
GŁÓWNY SKRYPT URUCHAMIAJĄCY CAŁY PROJEKT
Automatyzuje cały pipeline: od pobierania danych do ewaluacji
"""
import os
import sys
import subprocess

def print_header(text):
    """Drukuje ładny nagłówek"""
    print("\n" + "=" * 70)
    print(text.center(70))
    print("=" * 70 + "\n")


def run_script(script_name, description):
    """
    Uruchamia skrypt Python

    Args:
        script_name: Nazwa skryptu do uruchomienia
        description: Opis co skrypt robi

    Returns:
        True jeśli sukces, False jeśli błąd
    """
    print_header(description)

    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False
        )
        print(f"\n✅ {script_name} - ZAKOŃCZONY SUKCESEM")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {script_name} - BŁĄD!")
        print(f"Kod błędu: {e.returncode}")
        return False
    except FileNotFoundError:
        print(f"\n❌ Nie znaleziono pliku: {script_name}")
        return False


def show_menu():
    """Wyświetla menu wyboru"""
    print_header("🏥 PROJEKT KLASYFIKACJI CHORÓB PŁUC - MENU GŁÓWNE")

    print("Wybierz co chcesz zrobić:\n")
    print("  1. 🔽 Pobierz dane z Kaggle")
    print("  2. 🔍 Przeprowadź analizę EDA")
    print("  3. 🧠 Trenuj model Baseline CNN")
    print("  4. 🚀 Trenuj modele Transfer Learning")
    print("  5. 📊 Porównaj wszystkie modele")
    print("  6. ⚡ URUCHOM WSZYSTKO (pełny pipeline)")
    print("  7. ❌ Wyjdź")
    print("\n" + "-" * 70)

    choice = input("\nWybierz opcję (1-7): ").strip()
    return choice


def run_full_pipeline():
    """Uruchamia cały pipeline od początku do końca"""
    print_header("⚡ URUCHAMIANIE PEŁNEGO PIPELINE")

    steps = [
        ("download_data.py", "1/5: POBIERANIE DANYCH"),
        ("eda.py", "2/5: ANALIZA EKSPLORACYJNA DANYCH"),
        ("train_baseline.py", "3/5: TRENING BASELINE CNN"),
        ("train_transfer.py", "4/5: TRENING TRANSFER LEARNING"),
        ("evaluate.py", "5/5: PORÓWNANIE MODELI")
    ]

    for script, description in steps:
        success = run_script(script, description)
        if not success:
            print(f"\n⚠️  Pipeline zatrzymany z powodu błędu w: {script}")
            response = input("Czy chcesz kontynuować pomimo błędu? (t/n): ")
            if response.lower() != 't':
                return False

    print_header("✨ CAŁY PIPELINE ZAKOŃCZONY!")
    print("\n🎉 Gratulacje! Projekt jest gotowy!")
    print(f"📂 Sprawdź wyniki w folderze: results/")
    return True


def main():
    """Główna funkcja programu"""

    while True:
        choice = show_menu()

        if choice == '1':
            run_script("download_data.py", "POBIERANIE DANYCH Z KAGGLE")

        elif choice == '2':
            run_script("eda.py", "ANALIZA EKSPLORACYJNA DANYCH (EDA)")

        elif choice == '3':
            run_script("train_baseline.py", "TRENING BASELINE CNN")

        elif choice == '4':
            run_script("train_transfer.py", "TRENING TRANSFER LEARNING MODELS")

        elif choice == '5':
            run_script("evaluate.py", "PORÓWNANIE WSZYSTKICH MODELI")

        elif choice == '6':
            run_full_pipeline()

        elif choice == '7':
            print_header("👋 DO WIDZENIA!")
            print("Dziękuję za użycie programu!")
            break

        else:
            print("\n❌ Nieprawidłowy wybór! Wybierz 1-7.")

        if choice in ['1', '2', '3', '4', '5', '6']:
            input("\n\nNaciśnij Enter aby kontynuować...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Program przerwany przez użytkownika (Ctrl+C)")
        print("👋 Do widzenia!")
        sys.exit(0)
