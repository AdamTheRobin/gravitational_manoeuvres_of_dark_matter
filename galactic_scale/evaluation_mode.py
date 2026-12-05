import os

# directory with the single-star simulation results (absolute path, or relative to the repository root as here)
path_to_data = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manoeuvring_results")
)
# where evaluation_run.py writes its results
result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result_database.pkl")

# both can be overridden from the environment (used by tests/)
path_to_data = os.environ.get("GM_DATA_PATH", path_to_data)
result_path = os.environ.get("GM_RESULT_PATH", result_path)

v_max = 540     # upper edge of the input bins; v_esc ~ 544 km/s (Smith et al. 2007; 90 % interval 498-608 km/s)
velocity_distribution = "tMB"   # tMB (standard halo model), alt, tsallis or empirical; see velocity_distributions/
galactic_time = 13.808   # T_MW [Gyr]; Hergt & Scott (2025), JCAP 05, 092, "Some times in standard cosmology": t_0 = 13.808 Gyr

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
        "compute_interaction_term": False
        },
    "evaluation_toolbox": {
        "load_full_directory": False
        },
}
