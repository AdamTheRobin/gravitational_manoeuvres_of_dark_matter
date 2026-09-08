import os
import numpy as np
import pandas as pd

def createHistogramIntegrator(path, **kwargs):
    in_string = r"/velocityIn.txt"
    out_string = r"/velocityOut.txt"

    all_folders = list_immediate_folders(path)
    velocities = [int(x[18:]) for x in all_folders]

    sorting = np.argsort(velocities)
    velocities = np.array(velocities)[sorting]
    # print("Creating for following bins:", velocities)
    velocity_edges = velocities - velocities[0]
    velocity_edges = np.append(velocity_edges, velocity_edges[-1] + 2*velocities[0])
    # print("Velocity edges:", velocity_edges)

    velocity_histograms = {}
    velocity_parameters = {}
    import json

    for velocity in velocities:
        velocity_chunk = np.loadtxt(os.path.join(path, f"integratorvelocity{velocity}", "velocityOut.txt"))
        velocity_histograms[f"i{velocity}"], _ = np.histogram(np.linalg.norm(velocity_chunk, axis=-1), bins=velocity_edges)
        with open(os.path.join(path, f"integratorvelocity{velocity}", "parameters.json"), "r", encoding="utf-8") as f:
            velocity_parameters[f"i{velocity}"] = json.load(f)
    print(velocity_histograms)

    import pandas as pd
    df = pd.DataFrame(velocity_histograms)
    df = df.apply(np.log10)

    if kwargs.get("show_plot", False):

        import matplotlib.pyplot as plt
        import pandas as pd
        df = pd.DataFrame(velocity_histograms)
        df = df.apply(np.log10)
        print(df.keys())
        fig, ax = plt.subplots()
        im = ax.imshow(df, cmap=plt.get_cmap("jet"))
        cbar = plt.colorbar(im, ax=ax, label="Numbers")

        if kwargs.get("plot_title", False):
            ax.set_title(kwargs["plot_title"])
            ax.set_title(kwargs.get("plot_title"))

        ax.set_xlabel("Output Velocity Bins (km/s)")
        ax.set_ylabel("Input Velocity (km/s)")
        plt.show()

    return velocity_histograms, velocity_parameters

def createHistogram(path, **kwargs):
    in_string = r"/velocityIn.txt"
    out_string = r"/velocityOut.txt"

    def list_immediate_folders(path):
        if not os.path.exists(path):
            raise ValueError(f"The path '{path}' does not exist.")
        entries = os.listdir(path)
        folders = [entry for entry in entries if os.path.isdir(os.path.join(path, entry))]
        return folders

    all_folders = list_immediate_folders(path)
    velocities = [int(x[3:]) for x in all_folders]

    sorting = np.argsort(velocities)
    velocities = np.array(velocities)[sorting]
    # print("Creating for following bins:", velocities)
    velocity_edges = velocities - velocities[0]
    velocity_edges = np.append(velocity_edges, velocity_edges[-1] + 2*velocities[0])
    # print("Velocity edges:", velocity_edges)

    import pandas as pd
    import json

    h = {}
    velocity_histograms = {}
    velocity_parameters = {}

    for velocity in velocities:
        h[str(velocity)] = pd.read_csv(os.path.join(path, f"bin{velocity}", "histogram.txt"),sep="\t")
        velocity_histograms[f"i{velocity}"] = h[str(velocity)]["values"]
        with open(os.path.join(path, f"bin{velocity}", "parameters.json"), "r", encoding="utf-8") as f:
            velocity_parameters[f"i{velocity}"] = json.load(f)

    this_stellar_type = {"histograms" : velocity_histograms, "parameters" : velocity_parameters}
    firstKey = list(this_stellar_type["histograms"].keys())[0]
    N = len(this_stellar_type["histograms"][firstKey])

    if kwargs.get("combined", False):
        histogram = np.empty((N, N))
        for i, key in enumerate(this_stellar_type["histograms"].keys()):
            histogram[i,:] = this_stellar_type["histograms"][key]
        this_stellar_type["combined_histogram"] = histogram

    if kwargs.get("manoeuvre_matrix", False):
        histogram = np.empty((N, N))
        for i, key in enumerate(this_stellar_type["histograms"].keys()):
            flow = (((2 * this_stellar_type["parameters"][key]["boxSize"]) ** 3)
                    /this_stellar_type["parameters"][key]["totalTime"]
                    /this_stellar_type["parameters"][key]["activeSize"])
            histogram[i,:] = this_stellar_type["histograms"][key] * flow
        this_stellar_type["manoeuvre_matrix"] = histogram



    if kwargs.get("show_plot", False):
        import matplotlib.pyplot as plt
        import pandas as pd
        df = pd.DataFrame(this_stellar_type["histograms"])
        df = df.apply(np.log10)
        df = df.head(len(df) - 1)
        print(df.keys())
        fig, ax = plt.subplots()
        im = ax.imshow(df, cmap=plt.get_cmap("jet"))
        cbar = plt.colorbar(im, ax=ax, label="Numbers")


        if kwargs.get("plot_title", False):
            ax.set_title(kwargs["plot_title"])
            ax.set_title(kwargs.get("plot_title"))

        ax.set_xlabel("Output Velocity Bins (km/s)")
        ax.set_ylabel("Input Velocity (km/s)")
        plt.show()

    return this_stellar_type

def createAllSystemsHistogram(path=r"../simulation_results/kepler", **kwargs):
    systems = list_immediate_folders(path)
    allSystemsHistograms = {}
    for system in systems:
        allSystemsHistograms[system] = createHistogram(os.path.join(path, system), **kwargs)
    return allSystemsHistograms



if __name__ == "__main__":
    import pandas as pd
    # createHistogram(r"../simulation_results/zero_mass_star", plot_title="zero_mass_star", show_plot=False)
    # createHistogram(r"../simulation_results/G_with_zero_velocity", plot_title="G_with_zero_velocity", show_plot=False)
    df, par = createHistogramIntegrator(r"../simulation_results/kepler_vs_integrator_densely/integrator", plot_title="Gintegrator", show_plot=True)
    dfK = createHistogram(r"../simulation_results/kepler_vs_integrator_densely/kepler", plot_title="GKepler", show_plot=True)

    if True:
        import matplotlib.pyplot as plt
        # Ujisti se, že dfK["histograms"] je kompatibilní tvarově
        df = pd.DataFrame(df)
        dfK = pd.DataFrame(dfK["histograms"])

        # Výpočet poměru (po prvcích)
        ratio = df.div(dfK, fill_value=np.nan)

        # Vykreslení
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(ratio, cmap="jet", aspect="auto", origin="lower" )

        ax.set_title("Ratio of Integrator to Kepler Histograms")
        ax.set_xlabel("Output Velocity Bins (km/s)")
        ax.set_ylabel("Input Velocity Bins (km/s)")

        # Přidání barevné škály
        cbar = plt.colorbar(im, ax=ax, label="Ratio (Integrator / Kepler)")
        plt.tight_layout()
        plt.show()

    parK = dfK["parameters"]

    print(np.sum(dfK["histograms"]["i2"]))

    flows  = [par[key]["size"]/par[key]["totalTime"]/par[key]["activeSize"]*((2*par[key]["boxSize"])**3) for key in par.keys()]
    flowsK = [parK[key]["size"]/parK[key]["totalTime"]/parK[key]["activeSize"]*((2*parK[key]["boxSize"])**3) for key in parK.keys()]
    flows = np.array(flows)
    flowsK = np.array(flowsK)

    bins = np.array([int(key[1:]) for key in parK.keys()])

    allSystems = createAllSystemsHistogram(combined=True, manoeuvre_matrix=True)
    print(allSystems.keys())