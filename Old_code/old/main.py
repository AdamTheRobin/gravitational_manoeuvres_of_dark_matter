import os
import export_module
import accelerator
import scipy
import time

from particle_creator import *
from datetime import datetime

import particle_creator
import math

from particle_plotter import *
from particle_creator import generate_first_generation_particles
from step_function import step_function

import sys


if False:
    import numpy as np
    import matplotlib.patches as patches
    import step_function
    import json

    import seaborn as sns
    import pandas as pd
    import numpy.linalg as la

    from cmath import rect


    import timeit

def set_up_directories():
    c = datetime.now()
    current_date = c.strftime('%Y-%m-%d')
    current_time = c.strftime('%H-%M-%S')

    directories = {"default": "export",
                   "date": current_date,
                   "time": current_time}
    directories["default"] = directories["default"] + "/" + directories["date"] + "/" + directories["time"]

    # setting up directories
    if not os.path.isdir(directories["default"]):
        os.makedirs(directories["default"])

    os.startfile(os.path.realpath(directories["default"]))
    os.makedirs(directories["default"]+"/particle_export")

    return directories

directories = set_up_directories()

run_options = { "general": { "save_aborted" : True },
                "date" : directories["date"],
                "time" : directories["time"],
                }

box_length = 1e11
box_height = 1e10

params = {"particle_size": int(1e3),
          "step": 10,
          "initial_velocity": 1.0e5,
          "star_velocity": (1e5, 0, 0),  #
          "initial_star_position": (-box_length/2.+box_height/2., 0, 0),  # -1e11 / 2
          "initial_spawner_mode": "random_outside",
          "box_size": (box_length, box_height, box_height),
          "box_distribution": ("uniform", "uniform"),
          "fig_counter": 0,
          "star_mass": 1.989E30,  # v kg
          "star_radius": 696340000,  # v metrech
          "star_density": 0,  # přepočte se
          "potential_mode": True,
          "latest_particle_index": 0,
          "potential_type": "uniform_sphere_body",
          "run": {"TIME": 0},
          "track_trajectory": True,
          "numberOfDataExport": 0}

command_line = {"Working": ["Working", "Working.", "Working..", "Working..."],
                "Percents10": [f"{5 * i} %" for i in range(21)]}

if run_options["general"]["save_aborted"]:
    import atexit
    def exit_handler():
        print('My application is ending!')

        export = export_module.export_useful_particles(active_particles, particle_graveyard, params, star)
        export_module.export_full_run(export, params, directories)
        export_module.export_json_parameters(params, directories)
        export_module.add_to_history(params=params, directories=directories, run_options=run_options)

    atexit.register(exit_handler)

particle_graveyard = {}

# define run length
delka, sirka, vyska = params["box_size"]
rychlostx, rychlosty, rychlostz = params["star_velocity"]
if rychlostx != 0:
    max_time = (box_length/2.-box_height/2.) / rychlostx / params["step"]  # tohle by měla být délka/rychlost/dt
    print(max_time)
else:
    max_time = 10000000

params["step_count"] = max_time
params["run_length"] = max_time * params["step"]

time_range = np.arange(0, math.floor(max_time) * params["step"], params["step"])

length, width, height = params["box_size"]
params["length_probability"] = [length*width, length*width, width*height, width*height, height*length, height*length]
params["length_probability"] = np.array(params["length_probability"]) / np.sum(params["length_probability"])

check_list = {"potential": False}
def checking(check_list):
    if check_list["potential"]:
        p = {"position": np.append(np.linspace(-30, 30, 1000, endpoint=True), 1000 * [0])}
        s = {"position": (0, 0), "radius": 10, "mass": 1 / scipy.constants.G, "density": None}
        s["density"] = 3.0 / 4.0 / math.pi * s["mass"] / (s["radius"] ** 3.0)
        a = accelerator.acceleration(particles=p, star=s, body_type="uniform_sphere_body")
        fig, ax = plt.subplots()
        ax.plot(p[:, 0], a[:, 0], "o")
        plt.show()
checking(check_list)

star = {"mass": params["star_mass"],
        "radius": params["star_radius"],
        "init_star_position": params["initial_star_position"],
        "init_star_velocity_vector": np.array(params["star_velocity"]),
        "density": 3.0 / 4.0 / math.pi * params["star_mass"] / (params["star_radius"] ** (3.0)),
        ## chyba tady byla,
        "position": params["initial_star_position"],
        "velocity": np.array(params["star_velocity"])}


start_time = time.time()

# tady končíme s nastavením parametrů a začínáme s generováním první generace částic
# end of balast a začínáme numerickou simulaci

active_particles = generate_first_generation_particles(params, particle_graveyard=particle_graveyard,star=star)
average_time = 0
# tady začínáme s numerickou simulací

def check_graveyard_size(particle_graveyard):
    size = sys.getsizeof(particle_graveyard)
    if len(particle_graveyard.keys()) > 2000 or size > 1e6:
        return True
    return False

def empty_graveyard(active_particles, particle_graveyard,params, star):
    export_particles = export_module.export_useful_particles(active_particles, particle_graveyard, params, star)
    keys = export_module.export_keys(active_particles,particle_graveyard)
    for key in keys:
        particle_graveyard.pop(key)
    export_module.export_full_run(export_particles, params, directories)
    return export_particles

official_start_time = time.time()
for t_ind in range(len(time_range)):

    start_time = time.time()

    #print('\r', command_line["Working"][t_ind % 3], end='')
    #if t_ind % (len(time_range) / 10 / 2) == 0:
    #    # print to free command line
    #    print('\r', " ", end='')
    #    print(command_line["Percents10"][math.ceil(10 * t_ind / len(time_range)*2)])

    i = time_range[t_ind]

    step_function(step=params["step"], particles=active_particles, star=star, params=params)

    if params["track_trajectory"]:
        if params["numberOfDataExport"] == 1:
            particle_creator.save_particles(active_particles, particle_graveyard)
        else:
            particle_creator.save_particles(active_particles, particle_graveyard)
    extract_index, true_extracted_particles = particle_creator.extract_particles(active_particles, params=params, particle_graveyard=particle_graveyard)

    if params["potential_mode"]:
        for index in true_extracted_particles:
            p = particle_graveyard[str(index)]["last_position"]
            distance = np.linalg.norm(particle_graveyard[str(index)]["last_position"] - star["position"]) # nejistota
            particle_graveyard[str(index)]["potential"] = 2 * G * star["mass"] / distance

    particle_creator.fill_up_particles(old_particles=active_particles, star=star, params=params,
                                       particle_graveyard=particle_graveyard)

    if check_graveyard_size(particle_graveyard):
        export_particles = empty_graveyard(active_particles, particle_graveyard, params, star)

    end_time = time.time()
    delta_time = (time.time() - start_time)
    average_time = (average_time * t_ind + delta_time) / (t_ind + 1)
    estimeted_end = (max_time - t_ind - 1) * average_time
    if t_ind % (10) == 0:
        estimated_end_minutes = int(estimeted_end // 60)
        estimated_end_seconds = int(estimeted_end % 60)
        print('\r', f"Estimated end: {estimated_end_minutes} : {str(estimated_end_seconds).zfill(2)}, {t_ind} out of {len(time_range)}, {((t_ind+1)/len(time_range)):.1%}", end='')
    run_options["time"] = i

print('\n')
print(f"Estimated end: 0 : 00, {len(time_range)} out of {len(time_range)}, {(len(time_range) / len(time_range)):.1%}",
      end='\n')
official_end_time = time.time()
official_end = official_end_time - official_start_time
official_end_hours = int(official_end // 3600)
official_end_minutes = int(estimeted_end // 60)
official_end_seconds = int(estimeted_end % 60)
print(f"I took {official_end_hours} : {str(estimated_end_minutes).zfill(2)} : {str(estimated_end_seconds).zfill(2)} to run the simulation")

print("\n")