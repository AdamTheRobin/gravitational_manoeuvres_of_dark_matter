import numpy as np

def count_particles(particles: dict, params: dict) -> (list, list, list):
    random_p = []
    edges = []
    comp = []
    for y in particles.keys():
        if np.iscomplex(particles[y]["delta_v"]):
            # comp.append(np.imag(particles[y]["delta_v"]))
            real_part = np.real(particles[y]["delta_v"])
            imag_part = np.imag(particles[y]["delta_v"])
            comp.append(real_part - imag_part)
            #   if np.imag(particles[y]["delta_v"]) > 230000:
            #        print(y)
        else:
            if int(y) < params["particle_size"]:
                random_p.append(particles[y]["delta_v"])
            else:
                edges.append(particles[y]["delta_v"])
    return random_p, edges, comp
