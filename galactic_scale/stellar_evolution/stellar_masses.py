# initial (ZAMS) mass intervals [M_sun]
# O-K: Habets & Heintze (1981), A&AS 46, 193, Tab. VIII (B0 V 15.6, A0 V 2.07, F0 V 1.40, G0 V 1.04, K0 V 0.781, M0 V 0.454);
#      upper limit 100 M_sun: Romano et al. (2005)
# M/BD boundary: hydrogen-burning limit 0.070-0.074 M_sun (Burrows et al. 2001, in Perryman 2011, Sect. 9.1.1)
# BD lower limit: ~deuterium-burning limit (13 M_J = 0.012 M_sun; Perryman 2011 uses 10-78 M_J)
stars = {
        'O': (16, 100),
        'B': (2.1, 16),
        'A': (1.4, 2.1),
        'F': (1.04, 1.4),
        'G': (0.8, 1.04),
        'K': (0.45, 0.8),
        'M': (0.075, 0.45),
        'BD': (0.01, 0.075)
        }

# progenitor (initial) mass intervals of remnants [M_sun], single stars at solar metallicity
# Heger et al. (2003), ApJ 591, 288, Sect. 3 & Tab. 1; EAA (Pulsars / ZZ Ceti entries)
remnants = {
    'BH': (20, 100),
    'NS': (8, 20),
    'WD': (0.075, 8),        # lower limit irrelevant: stars below the turn-off have not died yet (Heaviside in SCH)
    }

stellar_masses = {"stars" : stars, "remnants" : remnants}
stellar_keys = list((stars | remnants).keys())
stars_keys = list(stars.keys())
remnants_keys = list(remnants.keys())
