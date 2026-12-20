# Rozpoznawanie wzorców w szeregach czasowych pracy silnika PMSM

Kod do pracy inżynierskiej **„Metody rozpoznawania wzorców w szeregach czasowych
w celu poprawy wyników modelowania regresji”**.

Projekt bada, czy automatyczna segmentacja cykli pracy silnika na stany
(K-Means, ukryte modele Markowa) poprawia regresję temperatury uzwojenia stojana.
Porównywane jest podejście klasyczne (regresja liniowa, sklejana, LSTM)
z podejściem „wzbogaconym” o etykiety stanów.

## Dane

Zbiór *Electric Motor Temperature* (laboratoryjne pomiary silnika PMSM,
Uniwersytet w Paderborn; 69 profili, 1,33 mln próbek, 2 Hz).
Pobierz plik `pmsm_temperature_data.csv` z Kaggle i umieść go w folderze `data/`.
Dane nie są przechowywane w repozytorium.

## Struktura repozytorium

```
pmsm-wzorce/
├── data/                         # dane wejściowe (poza repozytorium)
├── wyniki/                       # tabele, wykresy, modele (generowane)
│   ├── etap1/
│   └── etap2/
├── src/pmsm/                     # kod wielokrotnego użytku
│   ├── config.py                 # ścieżki i parametry wszystkich etapów
│   ├── dane.py                   # wczytywanie danych, podział po profilach
│   ├── cechy.py                  # cechy fizyczne, wygładzanie, dT/dt, EWMA
│   ├── analiza_szeregow.py       # stacjonarność (ADF + KPSS), cykliczność
│   ├── segmentacja.py            # K-Means, HMM, dobór k, filtr forward
│   ├── analiza.py                # związek stanów i zmiennych z temperaturą
│   ├── kodowanie.py              # reprezentacja symboliczna, zestawy cech
│   ├── modele.py                 # regresja liniowa i sklejana, modele per stan
│   ├── ewaluacja.py              # metryki, MAE per stan/profil, test Wilcoxona
│   ├── lstm.py                   # sieć LSTM: sekwencje 0,5 Hz, TBPTT, zapis modeli
│   ├── istotnosc.py              # istotność permutacyjna grup cech, analiza błędów
│   ├── wykresy.py                # wykresy do pracy
│   └── narzedzia.py              # zapis tabel i wykresów
├── skrypty/                      # uruchamianie kolejnych etapów
│   ├── etap1_analiza_i_segmentacja.py
│   ├── etap2_kodowanie_i_cechy.py
│   ├── etap2b_modele_bazowe.py
│   ├── etap3_lstm.py
│   └── etap4_istotnosc_i_bledy.py
├── tests/                        # testy (kauzalność cech, kodowanie stanów)
├── notebooks/                    # notatniki do eksploracji (opcjonalnie)
├── pyproject.toml
└── requirements.txt
```

Zasada podziału: **`src/pmsm/` zawiera funkcje, `skrypty/` tylko je wywołują
w ustalonej kolejności**. Parametry (liczba stanów, okna EWMA, profile testowe)
zmienia się wyłącznie w `config.py`.

## Instalacja

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # instaluje pakiet pmsm w trybie edycji
```

Skrypty działają też bez `pip install -e .`, bo same dodają `src/` do ścieżki.

## Uruchomienie

Z głównego folderu repozytorium:

```bash
python skrypty/etap1_analiza_i_segmentacja.py   # ok. 10-20 min na pełnym zbiorze
python skrypty/etap2_kodowanie_i_cechy.py       # wymaga wyników etapu 1
python skrypty/etap2b_modele_bazowe.py          # wymaga wyników etapu 2a
python skrypty/etap3_lstm.py                    # wymaga 2a (oraz 2b do porównań); 1-2 h na CPU
python skrypty/etap4_istotnosc_i_bledy.py       # wymaga 2a, 2b i 3; ok. 2 min
pytest                                          # testy
```

Aby nie zatrzymywać skryptów na oknach wykresów: `PMSM_SHOW_PLOTS=0`
(Windows PowerShell: `$env:PMSM_SHOW_PLOTS="0"`).
Inna lokalizacja danych: zmienna `PMSM_DATA_PATH`.

## Etapy

| Etap | Skrypt | Zakres | Główne wyniki |
| --- | --- | --- | --- |
| 1 | `etap1_analiza_i_segmentacja.py` | stacjonarność, ACF, cykliczność, filtracja, standaryzacja, segmentacja K-Means i HMM, skoki temperatury, korelacje, pamięć cieplna | `wyniki/etap1/` – tabele CSV, wykresy, `stany_wszystkie_profile.csv.gz`, `modele_etap1.joblib` |
| 2a | `etap2_kodowanie_i_cechy.py` | kauzalne etykiety HMM, kodowanie one-hot, cechy wzorców, segmenty i przejścia, eta², cechy EWMA, zestawy cech | `wyniki/etap2/` – `cechy_etap2.pkl`, `zestawy_cech.json`, tabele |
| 2b | `etap2b_modele_bazowe.py` | regresja liniowa (Ridge) i sklejana (B-splajny + Ridge) na 10 zestawach cech i w wariancie per stan; wybór alpha na walidacji; metryki globalne i per stan na teście; CV po profilach i test Wilcoxona | `wyniki/etap2b/` – `wyniki_test.csv`, `mae_per_stan_*.csv`, `test_wilcoxona.csv`, `predykcje_test.csv.gz`, wykresy |
| 3 | `etap3_lstm.py` | LSTM (64 neurony, 0,5 Hz, uczenie TBPTT na całych profilach) z wejściami klasycznymi i wzbogaconymi o one-hot stanów K-Means / HMM; 3 ziarna, zespół; test, per stan, CV i test Wilcoxona, także względem regresji z etapu 2b | `wyniki/etap3/` – `wyniki_test.csv`, `porownanie_z_regresja.csv`, `test_wilcoxona.csv`, `predykcje_test.csv.gz`, `modele/*.pt`, wykresy |
| 4 | `etap4_istotnosc_i_bledy.py` | istotność permutacyjna grup cech (regresja B3/B4, LSTM wzbogacony), współczynniki regresji liniowej; MAE w funkcji czasu od zmiany stanu i od początku profilu, rozkład błędów w stanach | `wyniki/etap4/` – `istotnosc_*.csv`, `mae_od_*.csv`, wykresy |

## Założenia metodyczne

- Podział na zbiory odbywa się **po profilach** (`profile_id`), nigdy po pojedynczych próbkach.
- Scaler, K-Means i HMM są uczone **wyłącznie na profilach treningowych**.
- Cechy wejściowe modeli są **kauzalne** (zależą tylko od przeszłości):
  EWMA zamiast filtra Savitzky’ego-Golaya, filtr forward HMM zamiast Viterbiego.
- Przeszłe wartości temperatury **nie są** wejściem modeli (zadanie „wirtualnego czujnika”).
