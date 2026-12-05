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
    # Self-test: sample the flux of a monoenergetic, isotropic beam (speed v) seen from a star
    # moving with speed V and compare with the analytic speed and angular distributions.
    import matplotlib.pyplot as plt
    from scipy.integrate import quad

    from Distributions_list import diracCM

    maxSize = 10000000
    v = 400
    V = 200
    v_min = np.abs(v-V)
    v_max = v+V

    distribution = diracCM(v, V)
    velocity, _ = FullAcceptReject(distribution.generateFluxPDF, maxSize)

    x = np.linspace(v_min, v_max, 1000)

    fig, ax = plt.subplots(2, 1, layout='compressed')

    # speed distribution in the stellar frame vs. u^2 on [|v - V|, v + V]
    norms = np.linalg.norm(velocity, axis=1)
    hist, edges, _ = ax[0].hist(norms, bins=100, cumulative=False, density=True)
    normalisation = 3 / (v_max ** 3 - v_min ** 3)
    ax[0].plot(x, x ** 2 * (normalisation))

    def angular_flux_distribution(cos_alpha, v_tilde, V):
        """
        UNNORMALISED angular flux Phi(cos_alpha) for the transformation v' = v - V,
        where v is isotropic with speed v_tilde. Accepts scalars (from quad) and arrays.
        """
        is_scalar = np.asarray(cos_alpha).ndim == 0
        cos_alpha = np.atleast_1d(np.asarray(cos_alpha, dtype=float))

        flux = np.zeros_like(cos_alpha)

        R_squared = v_tilde ** 2 - V ** 2 * (1.0 - cos_alpha ** 2)

        # small constant against division by zero at the boundaries
        epsilon = 1e-9

        # mask of valid values (positive argument of the square root)
        valid_mask = (R_squared > epsilon)

        if not np.any(valid_mask):
            return 0.0 if is_scalar else flux

        R = np.sqrt(R_squared[valid_mask])
        ca = cos_alpha[valid_mask]

        # === case 1: V <= v_tilde ===
        if V <= v_tilde:
            # one positive root: v_plus = R - V*ca
            v_plus = R - V * ca
            flux[valid_mask] = (v_tilde * (v_plus ** 3)) / R

        # === case 2: V > v_tilde (flux only in the backward hemisphere, cos_alpha < 0) ===
        else:
            case2_mask_indices = np.where(np.atleast_1d(ca < 0))[0]

            if case2_mask_indices.size > 0:
                R_case2 = R[case2_mask_indices]
                ca_case2 = ca[case2_mask_indices]

                term1 = -2.0 * v_tilde * V * ca_case2 / R_case2
                term2 = (3 * v_tilde ** 2 - 3 * V ** 2 + 4 * V ** 2 * ca_case2 ** 2)

                original_indices = np.where(np.atleast_1d(valid_mask))[0][case2_mask_indices]
                flux[original_indices] = term1 * term2

        # NaN/inf at the boundaries -> 0
        flux[~np.isfinite(flux)] = 0.0

        return flux[0] if is_scalar else flux

    # --- 1: total flux (normalisation constant) ---
    integrand = lambda ca: angular_flux_distribution(ca, v, V)
    total_flux, error = quad(integrand, -1, 1)

    print(f"Parameters: v_tilde = {v}, V = {V}")
    print(f"Total flux (normalisation constant): {total_flux}")
    print(f"Estimated integration error: {error}")

    # --- 2: normalised angular distribution ---
    cos_a_values = np.linspace(-1, 1, 500)
    unnormalized_flux = angular_flux_distribution(cos_a_values, v, V)
    normalized_flux = unnormalized_flux / total_flux

    # --- 3: plot against the sample ---
    ax[1].plot(cos_a_values, normalized_flux, lw=2,
               label=f"$p(\\cos \\alpha)$ for $\\tilde{{v}}={v}, V={V}$ (normalised)")
    ax[1].hist(velocity[:, 0]/norms, bins=100, density=True)

    # --- 4: check the normalisation ---
    area = np.trapezoid(normalized_flux, cos_a_values)
    print(f"Check: area under the normalised curve (numerical): {area:.6f}")

    plt.show()
