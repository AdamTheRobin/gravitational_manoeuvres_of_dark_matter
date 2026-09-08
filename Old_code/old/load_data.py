import pickle
import tkinter
from tkinter import filedialog
import glob


def get_folder():
    tkinter.Tk().withdraw() # prevents an empty tkinter window from appearing

    folder_path = filedialog.askdirectory()
    if not folder_path:
        print("Not folder")
        exit()
    return folder_path

def join_dictionary(dict1: dict = {}, dict2: dict = {}) -> dict:
    return {**dict1, **dict2}
def load_all_particles(folder_path) -> dict:
    particles = {}
    exports = glob.glob(folder_path + "/particle_export/*.pickle")
    for export in exports:
        with open(export, 'rb') as handle:
            loaded_particles = pickle.load(handle)
        particles = join_dictionary(particles, loaded_particles)
    return particles

def particles_by_function(folder_path,function):
    particles = {}
    exports = glob.glob(folder_path + "particle_export/*.pickle")
    for export in exports:
        file = folder_path + "/particle_export/" + export
        with open(file, 'rb') as handle:
            loaded_particles = pickle.load(handle)
        loaded_particles = function(loaded_particles)
        particles = join_dictionary(particles, loaded_particles)
    return particles

def load_params(folder_path):
    import json
    with open(folder_path + "/folder_params.json", 'rb') as handle:
        params = json.load(handle)
    return params

def load_all() -> (dict, dict):
    folder_path = get_folder()
    params = load_params(folder_path)
    particles = load_all_particles(folder_path)
    return params, particles
