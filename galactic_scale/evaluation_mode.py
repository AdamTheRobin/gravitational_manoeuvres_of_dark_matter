import os

# absolute path or change "manoeuvring_results"
path_to_data = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manoeuvring_results")
)

v_max = 540
velocity_distribution = "tMB"
galactic_time = 13.808   # T_MW [Gyr]; Hergt & Scott (2024), "Some Times in Standard Cosmology": t_0 = 13.808 Gyr

#### stellar_evolution_density
time_bins_num = 1000
mass_bins_num = 1000

#### function caching switches (function_caching.caching.cache_function), grouped by package
CACHE = {
    "stellar_evolution":
        {
        "evolve_stellars": False
        },
    "galactic_densities":
        {
        "NFW_density": False,
        "compute_interaction_term": False
        },
    "evaluation_toolbox": {
        "load_full_directory": False
        },
}
