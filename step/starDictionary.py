# Representative mass and radius of each stellar class (Table 1 of the paper).
# Sources: O, B, F, K, M -- Massey (2001), Encyclopedia of Astronomy and Astrophysics;
# A -- Monnier et al. (2012), arXiv:1211.6055; G -- the Sun; BD -- Oppenheimer et al. (1998);
# WD -- Bond et al. (2017); NS -- Heiselberg (2001); BH -- Ramachandran et al. (2025), arXiv:2504.05885.
# The "name" entries are written to the output parameter files as they were in the published runs.
from constants import sun

M = sun["mass"]
R = sun["radius"]

stars = {
    'O':    {"mass": 60*M,      "radius" : 10*R     },
    'B':    {"mass": 5*M,       "radius" : 2.7*R    },
    'A':    {"mass": 2.15*M,    "radius" : 2.418*R, "name": r"https://arxiv.org/pdf/1211.6055"},
    'F':    {"mass": 1.25*M,    "radius" : 1.2 * R, "name": r"https://arxiv.org/pdf/1211.6055"},
    'G':    {"mass": 1.*M,      "radius" : 1.0*R    },
    "K":    {"mass": 0.8*M,     "radius" : 0.7*R    },
    "M":    {"mass": 0.2*M,     "radius" : 0.2*R    },
    'BD':   {"mass": 0.04 * M,  "radius": 0.1 * R,
                                                        "name": "https://iopscience.iop.org/article/10.3847/1538-4357/ad0b12/pdf"},
    'WD':   {"mass": 1.018*M,   "radius" : 0.008098*R, "name": r"https://iopscience.iop.org/article/10.3847/1538-4357/aa6af8/pdf"},
    'NS':   {"mass": 1.4*M,     "radius" : 12, "name": r"https://ufn.ru/en/articles/2014/8/a/A"},
    'BH':   {"mass": 13.8*M,    "radius" : 45, "name": r"https://arxiv.org/pdf/2504.05885"}  # radius = 1.10 R_S
}
