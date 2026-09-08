import numpy as np
import matplotlib.pyplot as plt


def create_uniform_samples(N, a):
    """
    GENERÁTOR VZORKŮ (SAMPLER)
    Vytvoří N rovnoměrných vzorků pro x, y, z, phi, cos_theta.
    Funkce pro jednotlivé stěny si pak vyberou, co potřebují.
    """
    print(f"Generuji {N:,.0f} rovnoměrných bázových vzorků...")

    x_samples = np.random.uniform(-a, a, N)
    y_samples = np.random.uniform(-a, a, N)
    z_samples = np.random.uniform(-a, a, N)
    phi_samples = np.random.uniform(0, 2 * np.pi, N)
    cos_theta_samples = np.random.uniform(-1, 1, N)

    return {
        "N": N,
        "a": a,
        "x": x_samples,
        "y": y_samples,
        "z": z_samples,
        "phi": phi_samples,
        "cos_theta": cos_theta_samples
    }


def moje_funkce_e(samples, v, U, mu, face_type):
    """
    VYHODNOCOVAČ (VAŠE FUNKCE)
    Počítá excentricitu 'e' pro zadaný typ stěny ('X', 'Y', nebo 'Z').
    """

    # Rozbalení vzorků
    a = samples["a"]
    x = samples["x"]
    y = samples["y"]
    z = samples["z"]
    phi = samples["phi"]
    cos_theta = samples["cos_theta"]

    theta = np.arccos(cos_theta)
    sin_theta = np.sqrt(1.0 - cos_theta ** 2)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    # Vypočítáme v_inf^2 (stejné pro všechny)
    v_inf_mag_sq = v ** 2 + U ** 2 - 2 * v * U * cos_theta

    # --- Zde se logika větví podle typu stěny ---

    if face_type == 'X':
        # r = (a, y, z)
        r_vec_mag_sq = a ** 2 + y ** 2 + z ** 2
        r_dot_v_inf = (a * (v * cos_theta - U) +
                       y * (v * sin_theta * cos_phi) +
                       z * (v * sin_theta * sin_phi))

    elif face_type == 'Y':
        # r = (x, a, z)
        r_vec_mag_sq = x ** 2 + a ** 2 + z ** 2
        r_dot_v_inf = (x * (v * cos_theta - U) +
                       a * (v * sin_theta * cos_phi) +
                       z * (v * sin_theta * sin_phi))

    elif face_type == 'Z':
        # r = (x, y, a)
        r_vec_mag_sq = x ** 2 + y ** 2 + a ** 2
        r_dot_v_inf = (x * (v * cos_theta - U) +
                       y * (v * sin_theta * cos_phi) +
                       a * (v * sin_theta * sin_phi))
    else:
        raise ValueError("Neznámý typ stěny. Použijte 'X', 'Y', nebo 'Z'.")

    # Zbytek výpočtu je společný
    r_vec_mag = np.sqrt(r_vec_mag_sq)
    v_r_sq = v_inf_mag_sq + (2.0 * mu / r_vec_mag)

    r_dot_v_inf_sq = r_dot_v_inf ** 2
    h_inf_sq = r_vec_mag_sq * v_inf_mag_sq - r_dot_v_inf_sq
    h_inf_sq = np.maximum(0.0, h_inf_sq)

    e_sq = 1.0 + (v_r_sq * h_inf_sq) / (mu ** 2)
    vysledky = np.sqrt(e_sq)

    return vysledky


def calculate_weights(samples, v, U, face_type):
    """
    Počítá váhy (kolmý tok) pro danou stěnu.
    """

    cos_theta = samples["cos_theta"]
    phi = samples["phi"]

    if face_type == 'X':
        # W_x = |v_x| = |v*cos(theta) - U|
        return np.abs(v * cos_theta - U)

    elif face_type == 'Y':
        # W_y = |v_y| = |v*sin(theta)*cos(phi)|
        sin_theta = np.sqrt(1.0 - cos_theta ** 2)
        cos_phi = np.cos(phi)
        return np.abs(v * sin_theta * cos_phi)

    elif face_type == 'Z':
        # W_z = |v_z| = |v*sin(theta)*sin(phi)|
        sin_theta = np.sqrt(1.0 - cos_theta ** 2)
        sin_phi = np.sin(phi)
        return np.abs(v * sin_theta * sin_phi)
    else:
        raise ValueError("Neznámý typ stěny. Použijte 'X', 'Y', nebo 'Z'.")


def analyze_face(e_values, w_values):
    """
    Vrátí průměrnou excentricitu a průměrný tok pro danou stěnu.
    """
    # Vážený průměr excentricity
    avg_e = np.average(e_values, weights=w_values)

    # Průměrná váha (ta je úměrná celkovému toku F)
    avg_w = np.mean(w_values)

    return avg_e, avg_w


def plot_total_distribution(e_arrays, w_arrays, v, u, weighting, toPlot=False):
    """
    Vykreslí finální kombinovaný histogram ze všech stěn.
    """
    # Spojíme pole z [e_X, e_Y, e_Z] do jednoho velkého pole
    e_total = np.concatenate(e_arrays)

    # Spojíme pole z [w_X, w_Y, w_Z] do jednoho velkého pole
    w_total = np.concatenate(w_arrays)

    print("\n--- Vykresluji finální 'SUMA' distribuci ---")

    smallCut = 20



    if toPlot:
        bins = np.append(np.linspace(1, 5, smallCut, endpoint=False),
                         np.linspace(5, np.max(e_total), 190, endpoint=True))

        h, edges = np.histogram(e_total, bins=bins, weights=w_total)
        width = edges[1:] - edges[:-1]
        eee = np.sum((h / width / np.sum(h))[:smallCut - 1]) * weighting

        fig, ax = plt.subplots(1,2)
        for i in [0,1]:
            ax[i].bar(edges[:-1], h/width/np.sum(h)*weighting, width=width, align='edge')



            ax[i].set_title(f'Finální "SUMA" distribuce $e$ (v={v}, U={u})\n(Celkem {e_total.size:,.0f} vážených vzorků)',
                      fontsize=16)
            ax[i].set_xlabel('Excentricita $e$', fontsize=12)
            ax[i].set_ylabel('Vážená hustota pravděpodobnosti', fontsize=12)
            ax[i].legend()
            ax[i].grid(True, linestyle=':', alpha=0.6)



            if i == 0:
                ax[i].set_xlim(1,5)
                ax[i].set_ylim(0, (h/width/np.sum(h))[smallCut-1]*1.1*weighting)
            else:
                pass
                # ax[i].set_xscale('log')
        # Můžeme omezit osu x, pokud jsou extrémní odlehlé hodnoty
        # (Odkomentujte a upravte podle potřeby)
        # p99 = np.percentile(e_total, 99.9)
        # plt.xlim(0, p99)

        plt.show()
    else:
        bins = np.array([1.,5.,np.max(e_total)])

        h, edges = np.histogram(e_total, bins=bins, weights=w_total)
        width = edges[1:] - edges[:-1]
        eee = (h / width / np.sum(h))[0] * weighting
        return eee

# --- Hlavní spuštění ---

if __name__ == "__main__":
    if False:
        N_SAMPLES = 20_000_000
        R_sun_km = 695700.0
        PARAM_A = 1e8 * R_sun_km
        PARAM_MU = 1.3271244e11

        # Zvolte parametry V a U pro spuštění
        PARAM_V = 200.0
        PARAM_U = 200.0
        # PARAM_V = 500.0
        # PARAM_U = 200.0

        print(f"Spouštím 'SUMA' simulaci pro v={PARAM_V}, U={PARAM_U}")
        print("--------------------------------------------------")

        # Krok 1: Vygeneruj bázové vzorky
        vzorky = create_uniform_samples(N_SAMPLES, PARAM_A)

        # --- Stěna X ---
        print("\n[Stěna X: r=(a,y,z), W=|vx|]")
        e_X = moje_funkce_e(vzorky, PARAM_V, PARAM_U, PARAM_MU, 'X')
        w_X = calculate_weights(vzorky, PARAM_V, PARAM_U, 'X')
        avg_e_X, flux_X = analyze_face(e_X, w_X)
        print(f"  -> Průměr <e_X>: {avg_e_X:.4f}")
        print(f"  -> Relativní tok F_X: {flux_X:.4f}")

        # --- Stěna Y ---
        print("\n[Stěna Y: r=(x,a,z), W=|vy|]")
        e_Y = moje_funkce_e(vzorky, PARAM_V, PARAM_U, PARAM_MU, 'Y')
        w_Y = calculate_weights(vzorky, PARAM_V, PARAM_U, 'Y')
        avg_e_Y, flux_Y = analyze_face(e_Y, w_Y)
        print(f"  -> Průměr <e_Y>: {avg_e_Y:.4f}")
        print(f"  -> Relativní tok F_Y: {flux_Y:.4f}")

        # --- Stěna Z ---
        print("\n[Stěna Z: r=(x,y,a), W=|vz|]")
        e_Z = moje_funkce_e(vzorky, PARAM_V, PARAM_U, PARAM_MU, 'Z')
        w_Z = calculate_weights(vzorky, PARAM_V, PARAM_U, 'Z')
        avg_e_Z, flux_Z = analyze_face(e_Z, w_Z)
        print(f"  -> Průměr <e_Z>: {avg_e_Z:.4f}")
        print(f"  -> Relativní tok F_Z: {flux_Z:.4f}")

        # Krok 4: Vypočti celkový vážený průměr ("v sumě")

        numerator = (avg_e_X * flux_X) + (avg_e_Y * flux_Y) + (avg_e_Z * flux_Z)
        denominator = flux_X + flux_Y + flux_Z

        avg_e_total = numerator / denominator

        print("\n==================================================")
        print(f"✅ VÝSLEDEK 'V SUMĚ' (pro v={PARAM_V}, U={PARAM_U}):")
        print(f"   Celkový vážený průměr <e>_total ≈ {avg_e_total:.4f}")
        print("==================================================")

        # Krok 5: VYKRESLI CELKOVOU DISTRIBUCI


        plot_total_distribution(
            [e_X, e_Y, e_Z],
            [w_X, w_Y, w_Z],
            avg_e_total,
            PARAM_V,
            PARAM_U,
            4*PARAM_A**2)
    else:
        N_SAMPLES = 20_000_000
        R_sun_km = 695700.0
        P = np.logspace(2, 10, 40)*R_sun_km
        data = np.zeros_like(P)
        for i, PARAM_A in enumerate(P):
            PARAM_MU = 1.3271244e11

            # Zvolte parametry V a U pro spuštění
            PARAM_V = 200.0
            PARAM_U = 200.0
            # PARAM_V = 500.0
            # PARAM_U = 200.0

            print(f"Spouštím 'SUMA' simulaci pro v={PARAM_V}, U={PARAM_U}")
            print("--------------------------------------------------")

            # Krok 1: Vygeneruj bázové vzorky
            vzorky = create_uniform_samples(N_SAMPLES, PARAM_A)

            # --- Stěna X ---
            print("\n[Stěna X: r=(a,y,z), W=|vx|]")
            e_X = moje_funkce_e(vzorky, PARAM_V, PARAM_U, PARAM_MU, 'X')
            w_X = calculate_weights(vzorky, PARAM_V, PARAM_U, 'X')

            # --- Stěna Y ---
            print("\n[Stěna Y: r=(x,a,z), W=|vy|]")
            e_Y = moje_funkce_e(vzorky, PARAM_V, PARAM_U, PARAM_MU, 'Y')
            w_Y = calculate_weights(vzorky, PARAM_V, PARAM_U, 'Y')


            # --- Stěna Z ---
            print("\n[Stěna Z: r=(x,y,a), W=|vz|]")
            e_Z = moje_funkce_e(vzorky, PARAM_V, PARAM_U, PARAM_MU, 'Z')
            w_Z = calculate_weights(vzorky, PARAM_V, PARAM_U, 'Z')


            data[i] = plot_total_distribution(
                [e_X, e_Y, e_Z],
                [w_X, w_Y, w_Z],
                PARAM_V,
                PARAM_U,
                4 * PARAM_A ** 2)
    fig, ax = plt.subplots()
    ax.plot(P, data, marker='h')
    ax.set_xscale('log')
    ax.set_yscale('log')
    plt.show()