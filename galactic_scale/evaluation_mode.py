import os

# absolute path or change "manoeuvring_results"
path_to_data = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manoeuvring_results")
)

v_max = 540
velocity_distribution = "tMB"
galactic_time = 13.68

#### stellar_evolution_density
time_bins_num = 10000
mass_bins_num = 10000

#### function caching switches (function_caching.caching.cache_function), grouped by package
CACHE = {
    "stellar_evolution":
        {
        "evolve_stellars": True
        },
    "galactic_densities":
        {
        "NFW_density": True,
        "compute_interaction_term": True
        },
    "evaluation_toolbox": {
        "load_full_directory": True
        },
}
