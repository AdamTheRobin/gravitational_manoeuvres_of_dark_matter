# Physical constants used by the solver (km, kg, s).

# Newton's constant: 6.67430e-11 m^3 kg^-1 s^-2 (CODATA 2018), converted to km^3 kg^-1 s^-2
G = 6.67430e-11 * (1 / 1000) ** 3

# Solar mass [kg] and radius [km] used in all simulations.
# (IAU 2015 nominal values are 1.98841e30 kg and 6.957e5 km; kept as used for the published runs.)
sun = {"mass": 1.9891e30,
       "radius": 7e5}
