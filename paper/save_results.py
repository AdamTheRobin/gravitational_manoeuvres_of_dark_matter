import os
import pickle
from typing import Union


def save_to_nested_pickle(
        path: Union[str, list[str]],
        object_name: str,
        value,
        filepath: str = "results_paper.pkl"
):
    """
    Uloží hodnotu do pickle souboru pod zadanou cestu a název objektu.

    :param path: Cesta k zanoření jako řetězec oddělený mezerami ("hlavní první") nebo list.
    :param object_name: Název samotného objektu / klíče (např. "druhá").
    :param value: Výsledek/hodnota k uložení.
    :param filepath: Název souboru v aktuální složce (defaultně 'results.pkl').
    """
    # Zpracování cesty (převod ze stringu na list klíčů)
    if isinstance(path, str):
        keys = path.strip().split()
    else:
        keys = list(path)

    # Přidání názvu objektu jako posledního klíče
    if object_name:
        keys.append(object_name)

    if not keys:
        raise ValueError("Cesta ani název objektu nesmí být prázdné.")

    # 1. Načtení stávajícího souboru nebo vytvoření nového
    if os.path.exists(filepath):
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                if not isinstance(data, dict):
                    data = {}
        except (EOFError, pickle.UnpicklingError):
            data = {}
    else:
        data = {}

    # 2. Vytváření zanořené struktury
    current = data
    for key in keys[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]

    # 3. Uložení / přepsání hodnoty pod název objektu
    current[keys[-1]] = value

    # 4. Zápis do souboru
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)