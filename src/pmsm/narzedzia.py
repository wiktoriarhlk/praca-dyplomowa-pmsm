"""Drobne narzędzia wspólne dla skryptów: zapis tabel i wykresów, nagłówki."""

from pathlib import Path

import matplotlib.pyplot as plt

from . import config


def naglowek(tekst):
    """Wypisuje wyróżniony nagłówek sekcji w konsoli."""
    print("=" * 70, f"\n{tekst}\n" + "=" * 70)


def zapisz_tabele(tabela, out_dir, nazwa, index=True):
    """Zapisuje DataFrame do CSV w folderze wyników."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sciezka = out_dir / f"{nazwa}.csv"
    tabela.to_csv(sciezka, index=index)
    print(f"   -> zapisano {sciezka}")


def zakoncz_wykres(out_dir, nazwa, rect=None):
    """Zapisuje bieżący wykres jako PNG i opcjonalnie go wyświetla.

    rect - obszar dla tight_layout (np. miejsce na legendę pod wykresem).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=rect) if rect else plt.tight_layout()
    plt.savefig(out_dir / f"{nazwa}.png", dpi=150)
    if config.SHOW_PLOTS:
        plt.show()
    plt.close()
