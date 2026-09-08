import numpy as np
import random as ran
import scipy.stats as stats
def distribution(size, type, *arg):
    match type:
        case "maxwell":
            match arg[0]:
                case "default":
                    # ppf je inverzní funkce kumulativní distribuce a pomocí ní je mmožno interval (0,1) rozprostřít přesně podle dané distribuce
                    stats.maxwell.ppf(np.linspace(0,1, num=size, endpoint=True))
def uniform(size = 1):
    return np.random.rand(size,1)

def sym_uniform(size = 1, ell = 1):
    return ell*(np.random.rand(size,1)*2-1)

def signed_sqrt(size = 1, r = 1):
    dist = np.random.rand(size,1)
    dist = 2 * dist - 1
    dist = r*np.sign(dist) * np.sqrt(np.abs(dist))
    return dist

def sqrt(size = 1, r = 1):
    dist = np.random.rand(size,1)
    dist = r*np.sqrt(np.abs(dist))
    return dist