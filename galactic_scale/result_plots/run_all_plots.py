"""
Spustí všechny grafové skripty (*.py) ve složce result_plots.

    python run_all_plots.py                                 # všechny skripty, formáty z plot_options.py, bez zobrazení
    python run_all_plots.py --formats png jpg               # přepíše plot_options.SAVE_FORMATS
    python run_all_plots.py --show                          # zobrazí každý graf (další skript běží až po zavření okna)
    python run_all_plots.py --output-dir ../plots --dpi 300  # výstupy ../plots/pdf, ../plots/png, ../plots/jpg
    python run_all_plots.py --flat                          # bez podsložek
    python run_all_plots.py operator_matrix stellar_evolution_plot   # jen vybrané skripty (jméno s příponou i bez)

Vynechává se tento soubor, plot_options.py a soubory začínající "_".
"""
import argparse
import os
import runpy
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
EXCLUDED = {"run_all_plots.py", "plot_options.py"}


def find_scripts(selected=()):
    scripts = sorted(name for name in os.listdir(HERE)
                     if name.endswith(".py") and name not in EXCLUDED and not name.startswith("_"))
    if not selected:
        return scripts
    wanted = {name if name.endswith(".py") else name + ".py" for name in selected}
    unknown = wanted - set(scripts)
    if unknown:
        raise SystemExit(f"Neznámé skripty: {', '.join(sorted(unknown))}. K dispozici: {', '.join(scripts)}")
    return [name for name in scripts if name in wanted]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scripts", nargs="*", help="jen tyto skripty (výchozí: všechny)")
    parser.add_argument("--formats", nargs="+", help="formáty ukládání, např. png jpg pdf (výchozí: plot_options.SAVE_FORMATS)")
    parser.add_argument("--dpi", type=int, help="DPI rastrových formátů (výchozí: plot_options.DPI)")
    parser.add_argument("--output-dir", help="složka pro výstupy (výchozí: plot_options.OUTPUT_DIR)")
    parser.add_argument("--flat", action="store_true", help="neukládat do podsložek pdf/png/jpg, ale vše přímo do výstupní složky")
    parser.add_argument("--show", action="store_true", help="zobrazit grafy (výchozí: nezobrazovat)")
    args = parser.parse_args()

    if not args.show:
        import matplotlib
        matplotlib.use("Agg")   # bez oken, dávkový běh

    sys.path.insert(0, HERE)     # skripty dělají `import plot_options`
    os.chdir(HERE)               # skripty hledají databázi přes ../result_database.pkl
    import plot_options

    if args.formats:
        plot_options.SAVE_FORMATS = tuple(args.formats)
    if args.dpi:
        plot_options.DPI = args.dpi
    if args.output_dir:
        plot_options.OUTPUT_DIR = os.path.abspath(args.output_dir)
    if args.flat:
        plot_options.SUBFOLDERS = False
    plot_options.SHOW = args.show

    scripts = find_scripts(args.scripts)
    print(f"Formáty: {', '.join(plot_options._formats()) or '(neukládá se)'} | výstup: {plot_options.output_directory()}")

    results = {}
    for name in scripts:
        print(f"\n=== {name} ===")
        start = time.time()
        try:
            runpy.run_path(os.path.join(HERE, name), run_name="__main__")
            results[name] = f"OK ({time.time() - start:.1f} s)"
        except Exception:
            traceback.print_exc()
            results[name] = "CHYBA"

    print("\n=== Souhrn ===")
    for name, status in results.items():
        print(f"{name:35s} {status}")
    if any(status == "CHYBA" for status in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
