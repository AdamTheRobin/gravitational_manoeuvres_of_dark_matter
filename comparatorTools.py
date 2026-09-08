import numpy as np

def digit_difference(a, b):
    """
    Vektorově spočítá, na kolikáté cifře zleva se liší odpovídající prvky v a a b.
    Odolné proti 0, NaN, ±inf.
    """
    a = np.abs(np.asarray(a, float))
    b = np.abs(np.asarray(b, float))

    same = np.isclose(a, b, equal_nan=True)

    # náhrady, aby log10(0) nedal -inf
    a_safe = np.maximum(a, 1e-300)
    b_safe = np.maximum(b, 1e-300)
    diff = np.abs(a - b)
    diff_safe = np.maximum(diff, 1e-300)

    # spočti počet cifer (bez NaN a inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        n = np.floor(np.log10(np.maximum(a_safe, b_safe))) + 1
        d = np.floor(np.log10(diff_safe)) + 1

    # pozice první rozdílné cifry
    pos = n - d + 1

    # výsledky necháme float (kvůli NaN)
    return pos

def logarithmic_difference(a, b):
    """
    Vektorově spočítá, na kolikáté cifře zleva se liší odpovídající prvky v a a b.
    Odolné proti 0, NaN, ±inf.
    """
    a = np.abs(np.asarray(a, float))
    b = np.abs(np.asarray(b, float))
    diff = np.abs(a - b)
    log_diff = np.log10(diff)
    # výsledky necháme float (kvůli NaN)
    return log_diff