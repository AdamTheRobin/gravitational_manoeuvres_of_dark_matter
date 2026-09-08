from Distributions_core import DistributionClass
import numpy as np




def acceptRejectOnce(distribution, n: int = 2, ARmax: float = 1) -> (np.ndarray, np.ndarray):
    prob, to_test = distribution(n)
    a = len(prob)
    probability = np.random.rand(a) * ARmax
    c = np.abs(prob) >= probability
    if to_test.ndim != 1:
        to_keep = to_test[c, :]
    else:
        to_keep = to_test[c]
    fProbToKeep = prob[c]
    if np.any(np.isnan(to_keep)):
        raise ValueError("NaNs detected")
    return to_keep, fProbToKeep


def FullAcceptReject(distribution, size: int = 1, m: int = 100, ARmax: float = 1) -> (np.ndarray, np.ndarray):
    # * here for some reason I switched probability and particles pořadí
    current_particles, fluxProbability = acceptRejectOnce(distribution, size + m, ARmax=ARmax)
    current_size = current_particles.shape[0]
    i = 1
    while current_size < size:
        newPart, newProb = acceptRejectOnce(distribution, size - current_size + m)
        a = newPart.shape[0]
        current_particles = np.append(current_particles, newPart, axis=0)
        fluxProbability = np.append(fluxProbability, newProb)
        current_size = current_size + a
        if i % 1000 == 0:
            print(current_size)
            i=0
        else:
            i += 1
    if current_size > size:
        if current_particles.ndim == 1:
            current_particles = current_particles[:size]
        else:
            current_particles = current_particles[:size, :]
        fluxProbability = fluxProbability[:size]
    return current_particles, fluxProbability


if __name__ == '__main__':
    from Distributions_list import *
    maxSize = 10000000
    v = 400
    V = 200
    v_min = np.abs(v-V)
    v_max = v+V

    distribution = diracCM(v, V)
    velocity, _ = FullAcceptReject(distribution.generateFluxPDF, maxSize)

    from Distributions import *
    import matplotlib.pyplot as plt



    x = np.linspace(v_min, v_max, 1000)

    fig, ax = plt.subplots(2,1,layout='compressed')


    norms = np.linalg.norm(velocity, axis=1)
    hist, edges, _ = ax[0].hist(norms, bins=100, cumulative=False, density=True)
    normalisation = 3 / (v_max ** 3 - v_min ** 3)
    ax[0].plot(x, x ** 2 * (normalisation))

    import numpy as np
    import matplotlib.pyplot as plt
    # from scipy.integrate import quad


    def angular_flux_distribution(cos_alpha, v_tilde, V):
        """
        Počítá NENORMALIZOVANÝ úhlový tok Phi(cos_alpha) pro transformaci
        v' = v - V, kde v je izotropní s rychlostí v_tilde.

        Opraveno pro práci se skaláry (z quad) i vektory.
        """

        # --- OPRAVA ZAČÁTEK ---
        # Zjistíme, jestli byl vstup skalár, pro správný návrat na konci
        is_scalar = np.asarray(cos_alpha).ndim == 0

        # Zajistíme, že cos_alpha je VŽDY alespoň 1D pole
        cos_alpha = np.atleast_1d(np.asarray(cos_alpha, dtype=float))
        # --- OPRAVA KONEC ---

        # Vytvoříme výstupní pole (teď už je zaručeně 1D)
        flux = np.zeros_like(cos_alpha)

        # Výpočty potřebné pro obě větve
        R_squared = v_tilde ** 2 - V ** 2 * (1.0 - cos_alpha ** 2)

        # Malá konstanta, abychom se vyhnuli dělení nulou na hranicích
        epsilon = 1e-9

        # Maska platných hodnot (kde je argument odmocniny kladný)
        valid_mask = (R_squared > epsilon)

        if not np.any(valid_mask):
            # Pokud byl vstup skalár, vrať 0.0, jinak pole nul
            return 0.0 if is_scalar else flux

        # Provedeme výpočty pouze na platných hodnotách
        R = np.sqrt(R_squared[valid_mask])
        ca = cos_alpha[valid_mask]  # Zkráceně pro cos_alpha

        # === PŘÍPAD 1: V <= v_tilde (Pomalý ústup) ===
        if V <= v_tilde:
            # Jeden kladný kořen: v_plus = R - V*ca
            v_plus = R - V * ca

            # Vzorec: v_tilde * (v_plus)^3 / R
            flux[valid_mask] = (v_tilde * (v_plus ** 3)) / R

        # === PŘÍPAD 2: V > v_tilde (Rychlý ústup) ===
        else:
            # V tomto případě je tok pouze v zadní hemisféře (cos_alpha < 0)

            # Tato logika už byla správně opravena
            case2_mask_indices = np.where(np.atleast_1d(ca < 0))[0]

            if case2_mask_indices.size > 0:
                R_case2 = R[case2_mask_indices]
                ca_case2 = ca[case2_mask_indices]

                term1 = -2.0 * v_tilde * V * ca_case2 / R_case2
                term2 = (3 * v_tilde ** 2 - 3 * V ** 2 + 4 * V ** 2 * ca_case2 ** 2)

                original_indices = np.where(np.atleast_1d(valid_mask))[0][case2_mask_indices]

                # Teď už 'flux' není 0D, takže tento řádek funguje
                flux[original_indices] = term1 * term2

        # Ošetření případných NaN/Inf, které mohly vzniknout na hranicích
        flux[~np.isfinite(flux)] = 0.0

        # --- OPRAVA ZAČÁTEK ---
        # Pokud byl vstup skalár, vrať skalár. Jinak vrať pole.
        if is_scalar:
            return flux[0]
        else:
            return flux
        # --- OPRAVA KONEC ---


    # --- KROK 1: Spočítáme numericky celkový tok (normalizační konstantu) ---
    integrand = lambda ca: angular_flux_distribution(ca, v, V)
    total_flux, error = quad(integrand, -1, 1)

    print(f"Parametry: v_tilde = {v}, V = {V}")
    print(f"Celkový tok (normalizační konstanta): {total_flux}")
    print(f"Odhadovaná chyba integrace: {error}")

    # --- KROK 2: Vytvoříme normalizovanou funkci pro vykreslení ---
    cos_a_values = np.linspace(-1, 1, 500)
    unnormalized_flux = angular_flux_distribution(cos_a_values, v, V)
    normalized_flux = unnormalized_flux / total_flux

    # --- KROK 3: Vykreslení a ověření ---
    ax[1].plot(cos_a_values, normalized_flux, lw=2,
             label=f"$p(\cos \\alpha)$ pro $\\tilde{{v}}={v}, V={V}$ (Normalizováno)")

    ax[1].hist(velocity[:,0]/norms, bins=100, density=True)


    # --- KROK 4: Ověření ---
    area = np.trapz(normalized_flux, cos_a_values)
    print(f"Ověření: Plocha pod normalizovanou křivkou (numericky): {area:.6f}")





    plt.show()