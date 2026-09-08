import numpy as np

def scaleState(
    r, v, t=None,
    *,
    problem: str,          # "kepler" nebo "iho"
    mode: str,             # "to" (do škálovaných) nebo "from" (ze škálovaných)
    L: float,              # délková škála (kladná)
    mu: float = None,      # Kepler: pův. (mode="to") nebo škálované (mode="from") μ_s/μ
    mu_prime: float = 1,# Kepler: cílové μ' (definuje T a V)
    omega: float = None,   # IHO: pův. (mode="to") nebo škálované (mode="from") ω_s/ω
    omega_prime: float = 1 # IHO: cílové ω' (definuje T a V)
):
    """
    Škálování stavů pro Keplera (r¨ = -μ r/|r|^3) a IHO (r¨ = -ω^2 r).
    Podporuje obousměrně r, v, volitelně t.

    Parametry
    ---------
    r, v : ndarray (..., 3)
    t    : None nebo ndarray/scalar (...,)   — čas(y)
    problem : "kepler" | "iho"
    mode    : "to"   => fyzické -> škálované (r_s, v_s, t_s)
              "from" => škálované -> fyzické (r, v, t)
    L       : délková škála > 0
    Kepler  : nutné mu_prime; při mode="to" dodej fyzické mu; při "from" dodej škálované mu (μ_s)
    IHO     : nutné omega_prime; při mode="to" dodej fyzické omega; při "from" dodej škálované omega (ω_s)

    Návrat
    ------
    (r_out, v_out, t_out, param_out, scales)
      - param_out: Kepler => μ_out; IHO => ω_out
      - scales: dict(L=L, T=T, V=V)
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    if np.isscalar(r):
        return r
    problem = problem.lower()
    mode = mode.lower()
    if mode not in {"to", "from"}:
        raise ValueError("mode musí být 'to' nebo 'from'.")

    # ---- Kepler ----
    if problem == "kepler":
        if mu_prime is None or mu_prime <= 0:
            raise ValueError("Kepler: uveď kladné mu_prime (cílové μ').")
        # škály
        T = L*np.sqrt(L / mu)
        V = np.sqrt(mu / L)  # = sqrt(mu_prime/L)

        if mode == "to":
            if mu is None or mu <= 0:
                raise ValueError("Kepler mode='to': uveď kladné fyzické mu.")
            r_out = r / L
            v_out = v / V
            t_out = None if t is None else (np.asarray(t, float) / T)
        else:  # from
            if mu is None or mu <= 0:
                raise ValueError("Kepler mode='from': uveď kladné škálované mu (μ_s).")
            r_out = r * L
            v_out = v * V
            t_out = None if t is None else (np.asarray(t, float) * T)

        return r_out, v_out, t_out

    # ---- IHO ----
    elif problem == "iho":
        if omega_prime is None or omega_prime <= 0:
            raise ValueError("IHO: uveď kladné omega_prime (cílové ω').")
        # škály
        T = 1.0 / omega_prime
        V = L / T  # = L * ω'

        if mode == "to":
            if omega is None or omega <= 0:
                raise ValueError("IHO mode='to': uveď kladné fyzické omega.")
            r_out = r / L
            v_out = v / V
            t_out = None if t is None else (np.asarray(t, float) / T)
            omega_out = omega / omega_prime  # ω_s
        else:  # from
            if omega is None or omega <= 0:
                raise ValueError("IHO mode='from': uveď kladné škálované omega (ω_s).")
            r_out = r * L
            v_out = v * V
            t_out = None if t is None else (np.asarray(t, float) * T)
            omega_out = omega * omega_prime  # fyzické ω

        return r_out, v_out, t_out

    else:
        raise ValueError("problem musí být 'kepler' nebo 'iho'.")
