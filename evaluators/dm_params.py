# Default parameters for DM speed distributions.
# Edit here to change fiducial values without touching the distribution code.

PARAMS = {
    "tMB": {
        "v0": 220.0,        # circular speed [km/s]  (SHM / IAU recommended)
    },
    "alt": {
        "v0": 220.0,        # circular speed [km/s]
        "k":  3.5,          # Lisanti power index  (k=1: "soft" truncation; k→∞: hard cutoff)
    },
    "tsallis": {
        "v0": 220.0,        # circular speed [km/s]
        "q":  0.836,        # Tsallis entropic index  (Radick et al. 2020, fiducial)
    },
    "empirical": {
        "v0": 100.0,        # DM-only ErisDark best-fit v0 [km/s]  (Radick et al. 2020 §3.3)
        "p":  1.5,          # power index  (DM-only ErisDark, Radick et al. 2020)
    },
}
