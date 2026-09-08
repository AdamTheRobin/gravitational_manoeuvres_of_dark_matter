import numpy as np
import math


def _scalar_slog_float(n, base):
    """
    Pomocná skalární funkce pro spojitý super-logaritmus (slog).
    """
    n = float(n)
    base = float(base)
    log_base = math.log(base)  # Předpočítáme log(base) pro dělení

    # 1. Základní případy
    # slog_b(1) = 0 (tetrace o výšce 0 je 1)
    if n <= 1.0:
        return 0.0

    # 2. Rekurzivní část (implementovaná jako smyčka)
    # Budeme sčítat celou část 'h'
    h = 0.0
    while n > base:
        n = math.log(n) / log_base  # n = log_base(n)
        h += 1.0
        # Ochrana proti nekonečné smyčce, pokud logaritmus konverguje příliš pomalu
        if h > 100:
            return h

            # 3. Finální "zlomková" část
    # Nyní máme 1 < n <= base.
    # Výsledek je h + log_base(n)
    final_fraction = math.log(n) / log_base

    return h + final_fraction


# --- Hlavní funkce ---
# Vytvoření vektorizované verze pro NumPy
slog = np.vectorize(_scalar_slog_float)

# --- Příklad použití ---

print("--- Příklad se základem 2 ---")
# Vstupy, kde známe výsledek
# slog_2(4) = slog_2(2^2) = 2.0
# slog_2(16) = slog_2(2^(2^2)) = 3.0
arr_int = np.array([1.0, 2.0, 4.0, 16.0, 65536.0])
print(f"Vstupy: {arr_int}")
print(f"Slog_2: {slog(arr_int, base=2)}")

print("\n--- Příklad s 'float' výsledky (základ 2) ---")
# Zde uvidíme spojité hodnoty
# slog_2(8) = 1 + slog_2(log2(8)) = 1 + slog_2(3)
#           = 1 + (1 + slog_2(log2(3))) = 2 + slog_2(1.58...)
#           = 2 + log2(1.58...) = 2 + 0.66...
arr_float = np.array([3.0, 8.0, 32.0])
print(f"Vstupy: {arr_float}")
print(f"Slog_2: {slog(arr_float, base=2)}")
# např. pro 8: (log2(8)=3, log2(3)=1.58, log2(1.58)=0.66) -> 2 + 0.66 = 2.66

print("\n--- Příklad se základem 10 ---")
arr_10 = np.array([10.0, 100.0, 1e-9, 10 ** 100])
print(f"Vstupy: {arr_10}")
print(f"Slog_10: {slog(arr_10, base=10)}")