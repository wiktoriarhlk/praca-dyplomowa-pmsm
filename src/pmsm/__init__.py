"""Rozpoznawanie wzorców w szeregach czasowych pracy silnika PMSM
w celu poprawy wyników modelowania regresyjnego temperatury.

Moduły:
    config            - ścieżki i parametry wszystkich etapów
    dane              - wczytywanie danych, podział po profilach
    cechy             - cechy fizyczne, wygładzanie kauzalne, dT/dt, EWMA
    analiza_szeregow  - stacjonarność (ADF + KPSS), cykliczność
    segmentacja       - K-Means, HMM, dobór k, porównanie, filtr forward
    analiza           - związek stanów i zmiennych z temperaturą
    kodowanie         - reprezentacja symboliczna i zestawy cech
    modele            - regresja liniowa i sklejana, modele per stan
    ewaluacja         - metryki globalne/per stan/per profil, test Wilcoxona
    lstm              - sieć LSTM (sekwencje 0,5 Hz, uczenie TBPTT)
    istotnosc         - istotność permutacyjna grup cech, analiza błędów
    wykresy           - wykresy do pracy
    narzedzia         - zapis tabel i wykresów
"""
