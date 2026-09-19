import os

# absolute path or change "manoeuvring_results"
path_to_data = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manoeuvring_results")
)

v_max = 540
velocity_distribution = "tMB"
galactic_time = 13.68