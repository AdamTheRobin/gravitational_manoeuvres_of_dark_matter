import numpy as np
import scipy.constants as const
import numpy.linalg as la
import math

G = const.G


def acceleration(particles, star, body_type="single_point"):
    acceleration = 0
    match body_type:
        case "single_point":
            distance = np.linalg.norm(particles["position"] - star["position"], axis=1)
            smerovy_vektor = np.subtract(star["position"], particles["position"])
            acceleration = G * star["mass"] * smerovy_vektor / (distance ** 3)[:, np.newaxis]
            # axis = 1, protože počítáme normu v řádku

        case "uniform_sphere_body":
            distance = np.linalg.norm(particles["position"] - star["position"], axis=1)
            smerovy_vektor = np.subtract(star["position"], particles["position"])
            #if 1 > star["radius"]:
            #    Warning()
            distance = np.where(distance < 1.0, 1.0, distance)
            acceleration = G * np.multiply(smerovy_vektor,
                                           np.where(distance < star["radius"],
                                                    4.0 / 3.0 * math.pi * star["density"],
                                                    star["mass"] / (np.power(distance,3)))[:, np.newaxis])
            # print(np.where(distance < star["radius"]),True,False)

    return acceleration
