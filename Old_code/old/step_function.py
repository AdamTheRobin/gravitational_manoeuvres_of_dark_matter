from accelerator import acceleration

def step_function(step = 0.1, particles = None, star = None, tracking = False, params = None):
    particles["position"] += step * particles["velocity"]
    particles["velocity"] += step * acceleration(particles=particles, star=star, body_type=params["potential_type"])
    star["position"] += star["velocity"] * step
    particles["lifetime"] += 1
    params["run"]["TIME"] += step
