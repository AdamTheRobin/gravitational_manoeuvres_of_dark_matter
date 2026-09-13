import pickle
import os

DEFAULT_SOUBOR = "./data.pkl"


def zapis_do_pickle(
    cesta: str,
    data,
    soubor: str = DEFAULT_SOUBOR,
    override: bool = False,
) -> None:
    """Zapíše `data` do vnořeného slovníku v pickle souboru podle cesty typu "jedna dva tri"."""
    klice = cesta.split()
    if not klice:
        raise ValueError("Cesta musí obsahovat aspoň jeden klíč.")

    root = nacti_pickle(soubor)

    uzel = root
    for klic in klice[:-1]:
        hodnota = uzel.get(klic)
        if hodnota is None:
            uzel[klic] = {}
        elif isinstance(hodnota, dict):
            pass
        elif not override:
            raise ValueError(
                f"Klíč '{klic}' už existuje a není to dict (hrozí přepsání). "
                "Použij override=True pro vynucení."
            )
        else:
            uzel[klic] = {}
        uzel = uzel[klic]

    posledni = klice[-1]
    if posledni in uzel and not override:
        raise ValueError(
            f"Klíč '{posledni}' už existuje (hrozí přepsání dat). "
            "Použij override=True pro vynucení."
        )

    uzel[posledni] = data

    with open(soubor, "wb") as f:
        pickle.dump(root, f)


def nacti_pickle(soubor: str = DEFAULT_SOUBOR) -> dict:
    """Načte pickle soubor a vrátí obsažený dict. Pokud soubor neexistuje, vrátí prázdný dict."""
    if not os.path.exists(soubor):
        return {}
    with open(soubor, "rb") as f:
        root = pickle.load(f)
    if not isinstance(root, dict):
        raise TypeError(f"Soubor {soubor} neobsahuje dict.")
    return root


def vypis_strukturu(soubor: str = DEFAULT_SOUBOR) -> None:
    """Vypíše stromovou strukturu vnořených klíčů v pickle souboru."""
    root = nacti_pickle(soubor)
    if not root:
        print("(prázdné)")
        return
    _vypis_uzel(root, 0)


def _vypis_uzel(uzel: dict, uroven: int) -> None:
    odsazeni = "  " * uroven
    for klic, hodnota in uzel.items():
        if isinstance(hodnota, dict):
            print(f"{odsazeni}{klic}/")
            _vypis_uzel(hodnota, uroven + 1)
        else:
            print(f"{odsazeni}{klic}: {_shrnuti_hodnoty(hodnota)}")


def _shrnuti_hodnoty(hodnota) -> str:
    typ = type(hodnota).__name__
    try:
        if hasattr(hodnota, "shape"):
            return f"{typ} (shape={hodnota.shape})"
        return f"{typ} (len={len(hodnota)})"
    except TypeError:
        return f"{typ} = {hodnota!r}"
