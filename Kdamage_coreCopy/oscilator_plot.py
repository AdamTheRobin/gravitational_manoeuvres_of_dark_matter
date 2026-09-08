import numpy as np


# Matplotlib se neimportuje

# --- Hlavní Vektorizovaná Funkce pro Harmonický Oscilátor ---

def calculate_harmonic_oscillator_trajectory(R1_VECTORS, V1_VECTORS, R2_VECTORS, M_SPHERE, R_SPHERE, G=6.67430e-11,
                                             num_points=100):
    """
    Vypočítá souřadnice trajektorií v poli izotropního harmonického oscilátoru.
    Vrací: Pole souřadnic trajektorií tvaru (N, num_points, 3).
    """

    if R1_VECTORS.shape != V1_VECTORS.shape or R1_VECTORS.shape != R2_VECTORS.shape:
        raise ValueError("Všechna vstupní pole (R1, V1, R2) musí mít stejný tvar (N, 3).")

    N = R1_VECTORS.shape[0]

    # 1. Výpočet konstanty Omega (omega^2 = 4/3 * pi * G * rho)
    rho = M_SPHERE / (4 / 3 * np.pi * R_SPHERE ** 3)  # M_SPHERE je skalár, rho je skalár
    omega2 = (4 / 3) * np.pi * G * rho
    omega = np.sqrt(omega2)  # Skalární hodnota (Nezávislá na N)

    # 2. Vektorizovaný výpočet konstant A a B
    A_VECTORS = R1_VECTORS  # (N, 3)
    # B = V1 / omega (Vektorizované dělení)
    B_VECTORS = V1_VECTORS / omega  # (N, 3)

    # 3. Vektorizovaný výpočet parametrů pro určení delta_t (lambda = omega*delta_t)

    # Skalární součiny:
    A_dot_R2 = np.sum(A_VECTORS * R2_VECTORS, axis=1)  # (N,)
    A_dot_B = np.sum(A_VECTORS * B_VECTORS, axis=1)  # (N,)
    B_dot_R2 = np.sum(B_VECTORS * R2_VECTORS, axis=1)  # (N,)
    A_dot_A = np.linalg.norm(A_VECTORS, axis=1) ** 2  # (N,)
    B_dot_B = np.linalg.norm(B_VECTORS, axis=1) ** 2  # (N,)

    # Sestavení matice a pravé strany pro řešení skalárního systému Ax = b
    # x = [cos(lambda), sin(lambda)]^T

    # Determinant matice D = (A.A)*(B.B) - (A.B)^2
    D = A_dot_A * B_dot_B - A_dot_B ** 2  # (N,)

    # Předpokládáme, že trajektorie vede z R1 do R2 v nejkratším čase

    # cos(lambda) a sin(lambda) z řešení Cramerovým pravidlem:
    # cos(lambda) = ( (B.B)*(A.R2) - (A.B)*(B.R2) ) / D
    # sin(lambda) = ( (A.A)*(B.R2) - (A.B)*(A.R2) ) / D

    cos_lambda = (B_dot_B * A_dot_R2 - A_dot_B * B_dot_R2) / D
    sin_lambda = (A_dot_A * B_dot_R2 - A_dot_B * A_dot_R2) / D

    # Nalezení lambda = omega * delta_t (pomocí atan2 pro správný kvadrant)
    lambda_final = np.arctan2(sin_lambda, cos_lambda)  # (N,)

    # Zajistíme, že lambda je kladné (propademe se dopředu v čase)
    lambda_final = np.where(lambda_final < 0, lambda_final + 2 * np.pi, lambda_final)

    # 4. Generování bodů trajektorie v čase t

    # Vektor času (0 až delta_t)
    delta_t = lambda_final / omega  # (N,)
    # Vytvoření 2D pole času (N, num_points)
    t_interp = np.linspace(0, 1, num_points)
    t_array = delta_t[:, np.newaxis] * t_interp  # (N, num_points)

    # Vektorizované řešení: r(t) = A cos(omega*t) + B sin(omega*t)
    # Rozšíření omega (skalár)
    omega_t_array = omega * t_array  # (N, num_points)

    # Rozšíření A a B: (N, 3) -> (N, 1, 3)
    A_VECTORS_b = A_VECTORS[:, np.newaxis, :]
    B_VECTORS_b = B_VECTORS[:, np.newaxis, :]

    # Výsledné pole: (N, num_points, 3)
    r_segments = (
            np.cos(omega_t_array)[:, :, np.newaxis] * A_VECTORS_b +
            np.sin(omega_t_array)[:, :, np.newaxis] * B_VECTORS_b
    )

    return r_segments


# --- Příklad použití ---

if __name__ == '__main__':
    # Vstupní data
    G = 6.67430e-11  # Gravitační konstanta
    M_SPHERE = 5.972e24  # Hmotnost Země [kg]
    R_SPHERE = 6371e3  # Poloměr Země [m]
    NUM_POINTS = 100

    # Trajektorie 1: Začíná v [R, 0, 0]. Vrací se do [0, R, 0] za 1/4 periody.
    R1 = R_SPHERE
    V_initial = np.sqrt(4 / 3 * np.pi * G * (M_SPHERE / (4 / 3 * np.pi * R_SPHERE ** 3))) * R_SPHERE

    R1_VECTORS = np.array([[R1, 0, 0]])
    V1_VECTORS = np.array([[0, V_initial, 0]])
    R2_VECTORS = np.array([[0, R1, 0]])

    # Trajektorie 2 (Obecnější):
    R1_VECTORS = np.concatenate((R1_VECTORS, np.array([[R1, 0, 0]])), axis=0)
    V1_VECTORS = np.concatenate((V1_VECTORS, np.array([[0.5 * V_initial, 0.5 * V_initial, 0]])), axis=0)
    R2_VECTORS = np.concatenate((R2_VECTORS, np.array([[-R1 * 0.5, R1 * 0.866, 0]])), axis=0)  # ~120 stupňů oblouk

    trajectory_points = calculate_harmonic_oscillator_trajectory(R1_VECTORS, V1_VECTORS, R2_VECTORS, M_SPHERE, R_SPHERE,
                                                                 G, NUM_POINTS)

    # Ověření výsledného tvaru: (N=2, num_points=100, 3)
    print(f"Trajektorie v poli harmonického oscilátoru vypočtena. Tvar pole: {trajectory_points.shape}")
    print(f"Startovní bod T1 [r1]: {trajectory_points[0, 0, :]}")
    print(f"Koncový bod T1 [r2]: {trajectory_points[0, -1, :]}")