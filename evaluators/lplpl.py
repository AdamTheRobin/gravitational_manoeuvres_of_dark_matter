from pathlib import Path
import re
import json
import pandas as pd


def load_simulation_data(root_path):
    root = Path(root_path)
    results = {}

    # 1. Najdeme všechny složky obsahující simulace (ty, co mají v sobě 'histograms')
    sim_folders = [p.parent for p in root.rglob("histograms") if p.is_dir()]

    for folder in sim_folders:
        folder_name = folder.name
        # Inicializace struktury pro danou složku
        results[folder_name] = {
            "histograms": {},
            "outputs": {}
        }

        hist_dir = folder / "histograms"
        output_dir = folder / "outputs"

        # 2. Načtení všech HISTOGRAMŮ do složky 'histograms'
        if hist_dir.exists():
            for hist_file in hist_dir.glob("histogram_GFV*.txt"):
                match = re.search(r'histogram_(GFV\d+)', hist_file.name)
                if match:
                    gfv_id = match.group(1)
                    try:
                        df_h = pd.read_csv(hist_file, sep=r'\s+', engine='python')
                        # Uložíme jako dict se seznamy hodnot
                        results[folder_name]["histograms"][gfv_id] = df_h.to_dict(orient='list')
                    except Exception as e:
                        print(f"Chyba při čtení TXT {hist_file.name}: {e}")

        # 3. Načtení všech PARAMETRŮ do složky 'outputs'
        if output_dir.exists():
            for json_file in output_dir.glob("parameters_GFV*.json"):
                match = re.search(r'parameters_(GFV\d+)', json_file.name)
                if match:
                    gfv_id = match.group(1)
                    try:
                        with open(json_file, 'r') as f:
                            results[folder_name]["outputs"][gfv_id] = json.load(f)
                    except Exception as e:
                        print(f"Chyba při čtení JSON {json_file.name}: {e}")

    return results


# ==========================================
# POUŽITÍ
# ==========================================
if __name__ == "__main__":
    path = r"/Users/macadam/Documents/karolina_results/results/box_test_old/"
    data = load_simulation_data(path)

    # Příklad, jak se k tomu teď dostaneš:
    # histogram_30 = data['factor_-1']['histograms']['GFV30']
    # params_30    = data['factor_-1']['outputs']['GFV30']

    print("Načtené složky:", list(data.keys()))
    if data:
        prvni_slozka = list(data.keys())[0]
        print(f"Počet histogramů v {prvni_slozka}:", len(data[prvni_slozka]['histograms']))
        print(data[prvni_slozka]['histograms']["GFV530"])
