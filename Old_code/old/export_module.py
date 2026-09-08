import numpy as np
import os
import numpy.linalg as LA
import export_module

def norm(v):
    return LA.norm(v)


def export_keys(active_particles, particle_graveyard):
    graveyard_keys = list(particle_graveyard.keys())
    active_keys = np.array(active_particles["particle_index"], dtype=str)
    active_keys = set(active_keys)
    # https://stackoverflow.com/questions/3428536/how-do-i-subtract-one-list-from-another
    export_keys = [item for item in graveyard_keys if item not in active_keys]
    return export_keys
def export_useful_particles(active_particles, particle_graveyard, params, star):
    particle_export = {}
    # https://stackoverflow.com/questions/3428536/how-do-i-subtract-one-list-from-another
    export_keys = export_module.export_keys(active_particles, particle_graveyard)

    for key in export_keys:
        # print(id)
        # 1. rychlost - poslední rychlosti
        particle_export[key] = {}
        """
        particle_graveyard[id]["effective_velocity"] = np.linalg.norm(particle_graveyard[str(id)]["velocity"][-1]) - particle_graveyard[str(id)]["potential_velocity"]
        delta_v = particle_graveyard[id]["effective_velocity"] - params["initial_velocity"]  # np.linalg.norm(particle_graveyard[id]["velocity"][0])
        particle_export[id]["delta_v"] = delta_v
        """
        particle_export[key]["position"] = particle_graveyard[key]["position"]
        particle_export[key]["velocity"] = particle_graveyard[key]["velocity"]
        #if int(key) > 1000:
        #    print(key, np.linalg.norm(particle_graveyard[key]["velocity"][-1]))
        particle_export[key]["last_position"] = particle_graveyard[key]["last_position"]
        particle_export[key]["last_velocity"] = particle_graveyard[key]["last_velocity"]
        particle_export[key]["lifetime"] = particle_graveyard[key]["lifetime"]
        latest_velocity = particle_graveyard[key]["last_velocity"]
        latest_velocity_squared = np.sum(np.square(latest_velocity))
        potential = particle_graveyard[key]["potential"]
        particle_graveyard[key]["effective_velocity"] = np.emath.sqrt(latest_velocity_squared - potential)
        if np.iscomplex(particle_graveyard[key]["effective_velocity"]):
            print("Negative velocity")
            print(key, norm(particle_graveyard[key]["velocity"][0]), norm(particle_graveyard[key]["velocity"][-1]), latest_velocity_squared, potential)
        initial_velocity = params["initial_velocity"] ### zde by se ale mělo napočítat z původní rychlosti
        particle_export[key]["delta_v"] = particle_graveyard[key]["effective_velocity"] - initial_velocity

        particle_export[key]["spawn_time"] = particle_graveyard[key]["spawn_time"]
        if params["track_trajectory"]:
            if (LA.norm(particle_graveyard[key]["position"], axis=1) < star["radius"]).any():
                particle_export[key]["crossed_star"] = True
            else:
                particle_export[key]["crossed_star"] = False
    return particle_export

def save_run_params(run_params: dict):
    import json
    with open('run_history.json', 'r+') as file:
        # First we load existing data into a dict.
        file_data = json.load(file)
        # Join new_data with file_data inside emp_details
        file_data["emp_details"].append(run_params)
        # Sets file's current position at offset.
        file.seek(0)
        # convert back to json.
        json.dump(file_data, file, indent=4)

def export_full_run(particle_export, params, directories):
    import pickle
    with open(directories["default"] + "/particle_export/particle_output" + str(params["numberOfDataExport"]).zfill(3) + ".pickle", 'wb') as outfile:
        pickle.dump(particle_export, outfile, protocol=pickle.HIGHEST_PROTOCOL)
    params["numberOfDataExport"] = params["numberOfDataExport"] + 1

def export_params(params, directories):
    import pickle

    with open(directories["default"] + "/params.pickle", 'wb') as outfile:
        pickle.dump(params, outfile, protocol=pickle.HIGHEST_PROTOCOL)

# np.savetxt("export/" + current_date + "/" + current_time + "/final_product.txt", [particle_export[id]["delta_v"] for id in particle_export.keys()])

def export_json_parameters(params: dict, directories: dict):
    import json
    # params["length_probability"] = params["length_probability"].tolist()
    for key in params.keys():
        if type(params[key]) is np.ndarray:
            params[key] = params[key].tolist()

    with open(directories["default"] + "/folder_params.json", 'w') as fp:
        json.dump(params, fp)

def add_to_history(params, directories, run_options):
    import json

    # print(type(params["length_probability"]))
    # if params["length_probability"] is not list:
    #     params["length_probability"] = params["length_probability"].tolist()
    for key in params.keys():
        # print(str(params[key]), " ", type(params[key]))
        if type(params[key]) is np.ndarray:
            params[key] = params[key].tolist()
    with open("history_of_runs.json", 'a+') as fp:
        json.dump(params, fp, indent=4, separators=(", ", " = "))

