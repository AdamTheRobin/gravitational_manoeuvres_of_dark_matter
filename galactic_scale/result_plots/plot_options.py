"""
Společné nastavení ukládání a zobrazení grafů pro všechny skripty v result_plots.

Skripty volají:
    plot_options.save_figure("jmeno_grafu")   # uloží aktuální graf do všech formátů níže
    plot_options.show()                       # zobrazí graf (nebo ho zavře, když je SHOW = False)
"""
import os

import matplotlib.pyplot as plt

# ——— nastavení ———
SAVE_FORMATS = ("pdf", "png", "jpg")   # libovolná kombinace: "png", "jpg", "pdf" (funguje i "svg", "eps", "tiff"); () = neukládat
DPI = 600                       # rozlišení rastrových formátů (png, jpg, tiff); pdf/svg/eps jsou vektorové
OUTPUT_DIR = "."                # složka pro výstupy; relativní cesta se bere od složky result_plots
SUBFOLDERS = True               # True: každý formát do vlastní podsložky (OUTPUT_DIR/pdf, /png, /jpg), False: vše do OUTPUT_DIR
SHOW = True                     # zobrazit graf po uložení (run_all_plots.py to standardně vypíná)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ALIASES = {"jpeg": "jpg"}


def _formats():
    """SAVE_FORMATS jako seznam bez duplicit; přijímá i jeden řetězec ("png") nebo "png,jpg"."""
    formats = SAVE_FORMATS.replace(",", " ").split() if isinstance(SAVE_FORMATS, str) else SAVE_FORMATS
    normalised = []
    for fmt in formats:
        fmt = _ALIASES.get(fmt.lower().lstrip("."), fmt.lower().lstrip("."))
        if fmt not in normalised:
            normalised.append(fmt)
    return normalised


def output_directory():
    directory = OUTPUT_DIR if os.path.isabs(OUTPUT_DIR) else os.path.join(_HERE, OUTPUT_DIR)
    os.makedirs(directory, exist_ok=True)
    return directory


def save_figure(name, fig=None, dpi=None, **savefig_kwargs):
    """Uloží graf `name` (bez přípony) do všech formátů z SAVE_FORMATS, každý do podsložky OUTPUT_DIR/<formát>/
    (SUBFOLDERS = False = vše do OUTPUT_DIR). `dpi` přepíše výchozí DPI jen pro tento graf."""
    fig = plt.gcf() if fig is None else fig
    directory = output_directory()
    saved = []
    for fmt in _formats():
        target = os.path.join(directory, fmt) if SUBFOLDERS else directory
        os.makedirs(target, exist_ok=True)
        path = os.path.join(target, f"{name}.{fmt}")
        options = {"bbox_inches": "tight", "dpi": DPI if dpi is None else dpi, **savefig_kwargs}
        fig.savefig(path, **options)
        saved.append(path)
    if saved:
        print("saved: " + ", ".join(saved))
    return saved


def show():
    """plt.show(), pokud je SHOW zapnuté; jinak graf zavře (aby se při dávkovém běhu nehromadily figury)."""
    if SHOW:
        plt.show()
    else:
        plt.close("all")
