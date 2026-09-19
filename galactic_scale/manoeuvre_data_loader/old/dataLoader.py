from manoeuvre_data_loader.dataViewer import show_data
import newDataLoader
import numpy as np
import pandas as pd
from dataViewer import prepare_scatter, prepare_heatmap
import defaultPath
allSystems = newDataLoader.load_full_directory(defaultPath.to_data)
delta = 20
vmax = 540
Nmax = 48 # 28/48
Mmax = 27
from evaluation_toolbox.fluxPressure import flux_pressure


if True:
    v_centers = np.linspace(0, vmax, int(vmax/delta) + 1)
    v_centers = (v_centers[:-1] + v_centers[1:]) / 2

    unit_flux = flux_pressure(V=v_centers[:27], U=200)

    print(v_centers)

    """
    for key in allSystems.keys():
        allSystems[key]["histograms"] = pd.DataFrame(allSystems[key]["histograms"])
        allSystems[key]["parameters"].pop("stellarType", None)
        allSystems[key]["escapers"] = allSystems[key]["histograms"].iloc[-1]
        # Odstranit poslední řádek z původního DataFrame
        allSystems[key]["histograms"] = allSystems[key]["histograms"].iloc[:-1]
        allSystems[key]["parameters"] = pd.DataFrame(allSystems[key]["parameters"])
    """

    def prepare_data_from_parameters(allSystems, parameter_key):
        return {key : [allSystems[key]["parameters"][k][parameter_key] for k in allSystems[key]["parameters"].keys()]  for key in allSystems.keys()}

    def prepare_more_data_from_parameters(allSystems, parameter_keys):
        data = {}
        for key in parameter_keys:
            data[key] = prepare_data_from_parameters(allSystems, key)
        return data

    keys_to_load = ["boxSize", "size", "escapers", "crossing_fraction", "straight_line_fraction"]

    prep = prepare_more_data_from_parameters(allSystems, keys_to_load)
    # prep["inverse_totalTime"] = {key : 1/np.array(data["totalTime"][key], dtype=np.float64) for key in data["totalTime"].keys()}
    print(prep["size"].keys())
    prep["flow"] = {key : unit_flux*4*(np.array(prep["boxSize"][key], dtype=np.float64)**2)
                    for key in prep["size"].keys()}

    # print(np.array(data["flow"]["A"]))
    delta = 20
    delta_sq = delta*delta

    size = prep["size"][list(prep["size"].keys())[0]][0]

    print(prep["escapers"]["NS"])

    print(len(v_centers[:28]))

    data = {key : {
        "manoeuvre_vdf" : prepare_heatmap(np.array(allSystems[key]["histograms"])/delta/np.array(prep["size"][key])[:,None], xlabel="Output Velocity (km/s)", ylabel="Input Velocity (km/s)", extent=[0, vmax, 0, vmax]),
        "manoeuvre_vdf_LOG": prepare_heatmap(np.log10(allSystems[key]["histograms"]/delta/np.array(prep["size"][key])[:,None]), xlabel="Output Velocity (km/s)",
                                       ylabel="Input Velocity (km/s)", extent=[0, vmax, 0, vmax-400]),
        #"escapers" : prepare_scatter(x=v_centers[:27],
        #                             y=np.array(prep["escapers"][key], dtype=np.float64),
        #                             xlabel="Velocity (km/s)",
        #                             ylabel="Number of Escapers"),

        "flow" : prepare_scatter(x=v_centers[:27],
                                 y=prep["flow"][key],
                                 xlabel="Velocity (km/s)",
                                 ylabel="Flow (units)"),
        "flowLOG": prepare_scatter(x=v_centers[:27],
                                   y=np.log10(prep["flow"][key]),
                                   xlabel="Velocity (km/s)",
                                   ylabel="Flow (units)"),
        "boxSize" : prepare_scatter(x=v_centers[:27],
                                    y=prep["boxSize"][key],
                                    xlabel="Velocity (km/s)",
                                    ylabel="Length"),
        "boxFaceArea": prepare_scatter(x=v_centers[:27],
                                   y=4*np.array(prep["boxSize"][key],dtype=np.float64)**2,
                                   xlabel="Velocity (km/s)",
                                   ylabel="Length"),
        }
        for key in allSystems.keys()
    }

    import numpy as np

    def col_constant_with_midzero(rows: int,
                                  cols: int,
                                  start: int = -5,
                                  step: int = 1,
                                  band_width: int = 1,
                                  zero_diagonal: bool = True) -> np.ndarray:
        """
        Obdélníková matice (rows x cols):
          - každý sloupec má konstantní hodnotu (start + j*step)
          - uprostřed je nulový vodorovný pruh (šířka band_width)
          - diagonála se vynuluje pouze v čtvercové části (min(rows, cols))
        """
        # --- základní svislé pruhy ---
        vals = np.arange(start, start + cols * step, step)
        A = np.repeat(vals[None, :], rows, axis=0)

        # --- nulový pruh uprostřed (vodorovný) ---
        center = rows // 2
        half_band = band_width // 2
        A[center - half_band : center + half_band + (band_width % 2), :] = 0

        # --- diagonála uvnitř čtverce ---
        if zero_diagonal:
            square_size = min(rows, cols)
            for i in range(square_size):
                A[i, i] = 0

        return A

if False:

    cols = 544//4
    rows = 200
    test_matrix = col_constant_with_midzero(rows, cols)

    data["TEST_RECT"] = {"manoeuvre_vdf" : prepare_heatmap(col_constant_with_midzero(rows, cols),
                                                                         "sloupec = input velocity", "řádek = output velocity"),
                                       "row_operation" : prepare_heatmap(col_constant_with_midzero(rows, cols)
                                                                    *np.arange(rows)[:,np.newaxis], "sloupec = input velocity", "řádek = output velocity"),
                                       "column_operation" : prepare_heatmap(col_constant_with_midzero(rows, cols)
                                                                    *np.arange(cols), "sloupec = input velocity", "řádek = output velocity"),
                                       "flow": prepare_scatter(x=np.arange(cols), y=np.sum(test_matrix, axis=0), xlabel="Input velocity", ylabel="Flow")}
    data["TEST_SQ"] = {"manoeuvre_vdf" : prepare_heatmap(col_constant_with_midzero(544//4, 544//4), "sloupec = input velocity", "řádek = output velocity"),
                                  "row_operation" : prepare_heatmap(col_constant_with_midzero(544//4, 544//4)
                                                                    *np.arange(544//4)[:,np.newaxis], "sloupec = input velocity", "řádek = output velocity"),
                                  "column_operation" : prepare_heatmap(col_constant_with_midzero(544//4, 544//4)
                                                                    *np.arange(544//4), "sloupec = input velocity", "řádek = output velocity"),
                                  "flow": prepare_scatter(x=np.arange(cols), y=np.sum(test_matrix, axis=0), xlabel="Input velocity", ylabel="Flow")}
if False:
    calculate_total_rate_VEC = np.vectorize(calculate_total_rate)

    v_centers = np.linspace(0, vmax, int(vmax / delta) + 1)
    v_centers = (v_centers[:-1] + v_centers[1:]) / 2
    print(v_centers)

    for key in allSystems.keys():
        allSystems[key]["histograms"] = pd.DataFrame(allSystems[key]["histograms"])
        allSystems[key]["parameters"].pop("stellarType", None)
        allSystems[key]["escapers"] = allSystems[key]["histograms"].iloc[-1]
        # Odstranit poslední řádek z původního DataFrame
        allSystems[key]["histograms"] = allSystems[key]["histograms"].iloc[:-1]
        allSystems[key]["parameters"] = pd.DataFrame(allSystems[key]["parameters"])


    def prepare_data_from_parameters(allSystems, parameter_key):
        return {key: [allSystems[key]["parameters"][k][parameter_key] for k in allSystems[key]["parameters"].keys()] for
                key in allSystems.keys()}


    def prepare_more_data_from_parameters(allSystems, parameter_keys):
        data = {}
        for key in parameter_keys:
            data[key] = prepare_data_from_parameters(allSystems, key)
        return data


    keys_to_load = ["totalTime", "boxSize", "activeSize"]

    data = prepare_more_data_from_parameters(allSystems, keys_to_load)
    data["inverse_totalTime"] = {key: 1 / np.array(data["totalTime"][key], dtype=np.float64) for key in
                                 data["totalTime"].keys()}

    power = 3
    data["flow"] = {key: 2 ** power
                         * np.power(np.array(data["boxSize"][key], dtype=np.float64), power)
                         / np.array(data["totalTime"][key], dtype=np.float64)
                         / np.array(data["activeSize"][key], dtype=np.float64)
                    for key in data["totalTime"].keys()}

    # print(np.array(data["flow"]["A"]))
    delta = 4
    delta_sq = delta * delta

    data = {key: {
        "manoeuvre_vdf": prepare_heatmap(allSystems[key]["histograms"].to_numpy() / delta,
                                         xlabel="Output Velocity (km/s)", ylabel="Input Velocity (km/s)",
                                         extent=[0, vmax, 0, vmax]),
        "manoeuvre_vdf_LOG": prepare_heatmap(np.log10(allSystems[key]["histograms"].to_numpy() / delta),
                                             xlabel="Output Velocity (km/s)",
                                             ylabel="Input Velocity (km/s)", extent=[0, vmax, 0, vmax]),
        "escapers": prepare_scatter(x=v_centers,
                                    y=allSystems[key]["escapers"] / delta,
                                    xlabel="Velocity (km/s)",
                                    ylabel="Number of Escapers"),

        "tofs": prepare_scatter(x=v_centers,
                                y=data["totalTime"][key],
                                xlabel="Velocity (km/s)",
                                ylabel="Time of Flight (s)"),

        "tofsLOG": prepare_scatter(x=v_centers,
                                   y=np.log10(data["totalTime"][key]),
                                   xlabel="Velocity (km/s)",
                                   ylabel="Time of Flight (s)"),

        "flow": prepare_scatter(x=v_centers,
                                y=data["flow"][key],
                                xlabel="Velocity (km/s)",
                                ylabel="Flow (units)"),
        "flowLOG": prepare_scatter(x=v_centers,
                                   y=np.log10(data["flow"][key]),
                                   xlabel="Velocity (km/s)",
                                   ylabel="Flow (units)"),
    }
        for key in allSystems.keys()
    }

import numpy as np


def col_constant_with_midzero(rows: int,
                              cols: int,
                              start: int = -5,
                              step: int = 1,
                              band_width: int = 1,
                              zero_diagonal: bool = True) -> np.ndarray:
    """
    Obdélníková matice (rows x cols):
      - každý sloupec má konstantní hodnotu (start + j*step)
      - uprostřed je nulový vodorovný pruh (šířka band_width)
      - diagonála se vynuluje pouze v čtvercové části (min(rows, cols))
    """
    # --- základní svislé pruhy ---
    vals = np.arange(start, start + cols * step, step)
    A = np.repeat(vals[None, :], rows, axis=0)

    # --- nulový pruh uprostřed (vodorovný) ---
    center = rows // 2
    half_band = band_width // 2
    A[center - half_band: center + half_band + (band_width % 2), :] = 0

    # --- diagonála uvnitř čtverce ---
    if zero_diagonal:
        square_size = min(rows, cols)
        for i in range(square_size):
            A[i, i] = 0

    return A

if False:
    cols = 540 // 20
    rows = 200
    test_matrix = col_constant_with_midzero(rows, cols)
    if False:
        data["TEST_RECT"] = {"manoeuvre_vdf": prepare_heatmap(col_constant_with_midzero(rows, cols),
                                                              "sloupec = input velocity", "řádek = output velocity"),
                             "row_operation": prepare_heatmap(col_constant_with_midzero(rows, cols)
                                                              * np.arange(rows)[:, np.newaxis],
                                                              "sloupec = input velocity", "řádek = output velocity"),
                             "column_operation": prepare_heatmap(col_constant_with_midzero(rows, cols)
                                                                 * np.arange(cols), "sloupec = input velocity",
                                                                 "řádek = output velocity"),
                             "flow": prepare_scatter(x=np.arange(cols), y=np.sum(test_matrix, axis=0),
                                                     xlabel="Input velocity", ylabel="Flow")}
    data["TEST_SQ"] = {
        "manoeuvre_vdf": prepare_heatmap(col_constant_with_midzero(cols, cols), "sloupec = input velocity",
                                         "řádek = output velocity"),
        "row_operation": prepare_heatmap(col_constant_with_midzero(cols, cols)
                                         * np.arange(cols)[:, np.newaxis], "sloupec = input velocity",
                                         "řádek = output velocity"),
        "column_operation": prepare_heatmap(col_constant_with_midzero(cols, cols)
                                            * np.arange(cols), "sloupec = input velocity",
                                            "řádek = output velocity"),
        "flow": prepare_scatter(x=np.arange(cols), y=np.sum(test_matrix, axis=0), xlabel="Input velocity",
                                ylabel="Flow")}

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    viewer = show_data(data)
    # base = data["G_a100pct"]["flow"]["data"]["y"]
    # fig, ax = plt.subplots(subplot_kw={'projection' : '3d'})
    """
    my_keys = []
    for key in allSystems.keys():
        my_keys.append(int((key[:-3])[3:]))
    print(my_keys)
    values = np.sort(my_keys)
    arrFlow = np.zeros((len(values), len(v_centers)))

    for i, key in enumerate(values):
        arrFlow[i,:] = data[f"G_a{key}pct"]["flow"]["data"]["y"]
        print(arrFlow.shape)
    arrFlow = arrFlow.T

    arrTofs = np.zeros((len(values), len(v_centers)))

    for i, key in enumerate(values):
        arrTofs[i, :] = data[f"G_a{key}pct"]["tofs"]["data"]["y"]
        print(arrTofs.shape)
    arrTofs = arrTofs.T

    baseFlow = data[f"G_a100pct"]["flow"]["data"]["y"]
    baseTofs = data[f"G_a100pct"]["flow"]["data"]["y"]
    """

    if False:
        fig, ax = plt.subplots()

        mask = v_centers <= 200
        # mask = ~mask
        z = 6 * v_centers / (3 * v_centers ** 2 + 200 ** 2)
        z[mask] = 3 / (v_centers[mask] + 200)

        L = (float(5000000)*2)
        volume = L**3
        area = L**2

        for i, value in enumerate(values):
            if i == 0:
                ax.plot(v_centers, calculate_total_rate_VEC(v_centers, 200, 1000/volume, area))
        # ax.set_yscale('log')
        ax.set_title("Rates")
        ax.set_xlabel("Velocity (km/s)")
        ax.set_ylabel("Flow (units)")
        plt.show()

    if False:
        fig, ax = plt.subplots()

        mask = v_centers <= 200
        #mask = ~mask
        z = 6*v_centers/ (3*v_centers**2+200**2)
        z[mask] = 3/(v_centers[mask]+200)

        for i, value in enumerate(values):
            if i == 0:
                ax.plot(v_centers, (data[f"G_a{value}pct"]["flow"]["data"]["y"]))
        # ax.set_yscale('log')
        ax.set_title("Flow for different box sizes")
        ax.set_xlabel("Velocity (km/s)")
        ax.set_ylabel("Flow (units)")
        plt.show()

    if False:
        fig, ax = plt.subplots()

        for i, value in enumerate(values):
            ax.plot(v_centers, data[f"G_a{value}pct"]["tofs"]["data"]["y"])
        #ax.set_yscale('log')
        ax.set_title("Total TOF for different box sizes")
        ax.set_xlabel("Velocity (km/s)")
        ax.set_ylabel("TOF (s)")
        plt.show()

    if False:
        fig, ax = plt.subplots()

        for i, value in enumerate(values):
            ax.plot(v_centers, data[f"G_a{value}pct"]["tofs"]["data"]["y"]**(-1))
        #ax.set_yscale('log')
        ax.set_title("Total TOF for different box sizes")
        ax.set_xlabel("Velocity (km/s)")
        ax.set_ylabel("TOF (s)")
        plt.show()

    if False:
        fig, ax = plt.subplots()
        for i, center in enumerate(v_centers):
            if i % 10 == 0:
                ax.plot(values, arrFlow[i, :], label=f"{str(center)} km/s")
        ax.set_title("Flow dependence on box size for different input velocities")
        ax.set_xlabel("Box size factor (%)")
        ax.set_ylabel("Flow (units)")
        plt.show()

    if False:
        fig, ax = plt.subplots()
        for i, center in enumerate(v_centers):
            if i % 10 == 0:
                ax.plot(values[:-5], arrFlow[i, :-5]**(1/2), label=f"{str(center)} km/s")
        ax.set_title("Sqrt(Flow) dependence on box size for different input velocities")
        ax.set_xlabel("Box size factor (%)")
        ax.set_ylabel("Flow (units)")
        ax.legend()
        plt.show()

    if False:
        fig, ax = plt.subplots()
        for i, center in enumerate(v_centers):
            if i % 10 == 0:
                ax.plot(values[:], arrTofs[i,:], label=f"{str(center)} km/s")
        ax.set_title("TOF dependence on box size for different input velocities")
        ax.set_xlabel("Box size factor (%)")
        ax.set_ylabel("TOF (s)")
        ax.legend()
        plt.show()



    if False:
        ax.plot(v_centers, data[f"G_a{value}pct"]["tofs"]["data"]["y"])
        for i, center in enumerate(v_centers):
            print(arrFlow[i, :].shape)
            ax.plot(values, arrFlow[i, :])
            ax.plot(values, arrTofs[i, :])
        ax[0, 0].set_yscale('log')
        ax[0, 1].set_yscale('log')







