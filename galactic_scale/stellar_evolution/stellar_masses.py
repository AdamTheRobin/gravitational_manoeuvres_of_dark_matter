stars = {
        'O': (16, 100),
        'B': (2.1, 16),
        'A': (1.4, 2.1),
        'F': (1.04, 1.4),
        'G': (0.8, 1.04),
        'K': (0.45, 0.8),
        'M': (0.1, 0.45),
        'BD': (0.01, 0.08)
        }

remnants = {
    'BH': (20, 100),      # https://en.wikipedia.org/wiki/Black_hole (5-100)
    'NS': (8, 20),        # https://en.wikipedia.org/wiki/Neutron_star (0.7-2.5)
    'WD': (1, 8),         # 0.17-1.4 (https://en.wikipedia.org/wiki/White_dwarf) peaked at 0.6-0.7
        }

stellar_masses = {"stars" : stars, "remnants" : remnants}
stellar_keys = list((stars | remnants).keys())
stars_keys = list(stars.keys())
remnants_keys = list(remnants.keys())
