"""Hyperbolická trajektorie (např. gravitační flyby/rozptyl) s ohniskem v počátku."""

from collections import namedtuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path

from cube_section import cube_cross_section

TangentVectors = namedtuple("TangentVectors", ["inward", "outward"])
FlightTime = namedtuple("FlightTime", ["dt", "t1", "t2", "nu1", "nu2"])
EqualTimeVisualization = namedtuple(
    "EqualTimeVisualization",
    ["points", "tangents", "speeds", "tangent_arrows", "point_artist", "line_artist"],
)


def plane_basis(z_rotation_deg, y_tilt_deg):
    """Ortonormální báze (e_u, e_v, n) roviny procházející počátkem.

    Stejná konvence jako `cube_section.plane_normal`: základní rovina z=0
    (báze e_u=(1,0,0), e_v=(0,1,0), normála n=(0,0,1)) se nejdřív nakloní o
    `y_tilt_deg` (0-90°) kolem osy y, pak se celá báze otočí o
    `z_rotation_deg` (0-45° resp. libovolně) kolem osy z.

    `e_u` je tedy při `y_tilt_deg=0` přímo osa x otočená o `z_rotation_deg`
    v rovině xy - tj. "úhel projekce na xy rovinu měřené od x", jak chceš.
    `e_v` leží v rovině kolmo na `e_u`. Vrací (e_u, e_v, n), každý jako
    jednotkový vektor (3,).
    """
    theta = np.radians(y_tilt_deg)
    phi = np.radians(z_rotation_deg)

    Ry = np.array([
        [np.cos(theta), 0.0, np.sin(theta)],
        [0.0, 1.0, 0.0],
        [-np.sin(theta), 0.0, np.cos(theta)],
    ])
    Rz = np.array([
        [np.cos(phi), -np.sin(phi), 0.0],
        [np.sin(phi), np.cos(phi), 0.0],
        [0.0, 0.0, 1.0],
    ])
    R = Rz @ Ry

    e_u = R @ np.array([1.0, 0.0, 0.0])
    e_v = R @ np.array([0.0, 1.0, 0.0])
    n = R @ np.array([0.0, 0.0, 1.0])
    return e_u, e_v, n


def _rotate_in_plane(e_u, e_v, angle_deg):
    """Otočí bázi (`e_u`, `e_v`) o `angle_deg` v rovině, kterou rozpínají
    (kolem normály `n = e_u x e_v`). Používá se pro argument periapsia -
    natočení osy hyperboly v rámci její roviny, nezávisle na `z_rotation_deg`
    (ten určuje orientaci celé roviny, ne osu hyperboly v ní).
    """
    a = np.radians(angle_deg)
    new_u = np.cos(a) * e_u + np.sin(a) * e_v
    new_v = -np.sin(a) * e_u + np.cos(a) * e_v
    return new_u, new_v


def _box_polygon_local(z_rotation_deg, y_tilt_deg, e_u, e_v):
    """Řezný polygon krychle (viz `cube_section.cube_cross_section`) v lokálních
    2D souřadnicích roviny (vzhledem k počátku, na bázi `e_u`, `e_v`).

    Vrací pole tvaru (k, 2), seřazené po obvodu, nebo None, pokud rovina
    krychli neřeže v polygonu (méně než 3 průsečíky).
    """
    intersections, _ = cube_cross_section(z_rotation_deg, y_tilt_deg)
    pts = np.array(list(intersections))
    if len(pts) < 3:
        return None

    local = np.column_stack([pts @ e_u, pts @ e_v])
    centroid = local.mean(axis=0)
    order = np.argsort(np.arctan2(local[:, 1] - centroid[1], local[:, 0] - centroid[0]))
    return local[order]


def _clip_nu_to_polygon(polygon, e, p, sign, nu_inf, n_bisect=60):
    """Najde (bisekcí) největší |nu| se stejným znaménkem jako `sign`, pro které
    bod trajektorie ještě leží uvnitř `polygon` (Path v lokálních 2D souřadnicích).
    Předpokládá, že bod pro nu=0 (periapsium) uvnitř polygonu leží.
    """
    path = Path(polygon)

    def inside(nu):
        r = p / (1.0 + e * np.cos(nu))
        x, y = r * np.cos(nu), r * np.sin(nu)
        return path.contains_point((x, y))

    lo, hi = 0.0, sign * nu_inf * (1 - 1e-9)
    if not inside(lo):
        raise ValueError("periapsium leží mimo řezný polygon krychle - zmenši `periapsis`")
    if inside(hi):
        # asymptota je (skoro) v nekonečnu, uvnitř konečného polygonu být nemůže,
        # ale pro jistotu (velmi malá krychle / velké periapsis) vrať hi tak jak je
        return hi

    for _ in range(n_bisect):
        mid = (lo + hi) / 2.0
        if inside(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _outward_tangent_local(e, p, nu_edge, sign):
    """Jednotkový tečný vektor trajektorie v `nu_edge`, orientovaný "ven"
    (pryč od periapsia) - sdílená logika pro `endpoint_tangents` i
    `asymptote_segments` (default režim), ať se neliší směr.
    """
    r = p / (1.0 + e * np.cos(nu_edge))
    dr = e * np.sin(nu_edge) * r ** 2 / p
    tangent = np.array([
        dr * np.cos(nu_edge) - r * np.sin(nu_edge),
        dr * np.sin(nu_edge) + r * np.cos(nu_edge),
    ])
    tangent /= np.linalg.norm(tangent)
    return sign * tangent  # rostoucí |nu| = pryč od periapsia = "ven"


def asymptote_segments(deflection_deg, z_rotation_deg, y_tilt_deg, periapsis=None,
                        impact_parameter=None, periapsis_rotation_deg=0.0,
                        length=None, show_crossing=False):
    """Obě asymptoty hyperboly (viz `hyperbola_points`).

    Defaultně (`show_crossing=False`): tečná polopřímka z bodu, kde
    trajektorie opouští řezný polygon krychle, ve SKUTEČNÉM lokálním směru
    tečny v tom bodě (stejný výpočet jako `endpoint_tangents`) - žádné
    zalomení, vždy napojená na křivku, vždy blízko krychle.

    Pokud `show_crossing=True`: skutečné (matematicky přesné) nekonečné
    přímky procházející STŘEDEM hyperboly (ne ohniskem, ve vzdálenosti a*e
    od ohniska) - obě procházejí týmž bodem, takže se viditelně protnou, ale
    ten bývá typicky daleko mimo krychli, takže pohled se musí zoomnout, ať
    se to vejde (viz `plot_hyperbola(..., fit_axes_to_content=True)`).
    POZOR: v tomhle režimu úsečka NEMUSÍ procházet blízko krychle vůbec
    (viz `endpoint_tangents` pro verzi ukotvenou na křivce).

    `length` je délka úsečky (default: polovina "poloměru" řezného
    polygonu krychle) - v `show_crossing` režimu jako podíl navíc na obou
    koncích. `periapsis_rotation_deg` viz `hyperbola_points`. Vrací seznam
    dvou polí tvaru (2, 3) - start a konec každé asymptoty (prázdný
    seznam v default režimu, pokud rovina krychli neřeže).
    """
    delta = np.radians(deflection_deg)
    e = 1.0 / np.sin(delta / 2.0)
    periapsis = _resolve_periapsis(e, periapsis, impact_parameter)
    a = periapsis / (e - 1.0)

    e_u, e_v, _ = plane_basis(z_rotation_deg, y_tilt_deg)
    if periapsis_rotation_deg:
        e_u, e_v = _rotate_in_plane(e_u, e_v, periapsis_rotation_deg)

    polygon = _box_polygon_local(z_rotation_deg, y_tilt_deg, e_u, e_v)

    if show_crossing:
        center_local = np.array([a * e, 0.0])
        directions_local = [
            np.array([-1.0, np.sqrt(e ** 2 - 1.0)]),
            np.array([-1.0, -np.sqrt(e ** 2 - 1.0)]),
        ]
        segments = []
        for d in directions_local:
            d = d / np.linalg.norm(d)
            t_star = -(center_local @ d)  # t, kde je přímka nejblíž ohnisku (0, 0)
            t_lo, t_hi = sorted((0.0, t_star))
            pad = (length if length is not None else 0.15) * (t_hi - t_lo)
            t_lo, t_hi = t_lo - pad, t_hi + pad
            local_pts = np.array([center_local + t_lo * d, center_local + t_hi * d])
            segments.append(local_pts[:, 0:1] * e_u[None, :] + local_pts[:, 1:2] * e_v[None, :])
        return segments

    if polygon is None:
        return []

    nu_inf = np.arccos(-1.0 / e)
    p = a * (e ** 2 - 1.0)
    seg_length = length if length is not None else 0.5 * np.max(np.linalg.norm(polygon, axis=1))

    segments = []
    for sign in (-1, +1):
        nu_edge = _clip_nu_to_polygon(polygon, e, p, sign, nu_inf)
        r = p / (1.0 + e * np.cos(nu_edge))
        point_local = np.array([r * np.cos(nu_edge), r * np.sin(nu_edge)])
        direction_local = _outward_tangent_local(e, p, nu_edge, sign)
        end_local = point_local + seg_length * direction_local
        local_pts = np.array([point_local, end_local])
        segments.append(local_pts[:, 0:1] * e_u[None, :] + local_pts[:, 1:2] * e_v[None, :])

    return segments


def endpoint_tangents(deflection_deg, z_rotation_deg, y_tilt_deg, periapsis=None,
                       impact_parameter=None, periapsis_rotation_deg=0.0,
                       length=None, flip_direction=False):
    """Tečné vektory trajektorie v obou koncových bodech (tam, kde opouští
    řezný polygon krychle) - `inward` směřuje zpátky dovnitř (k periapsiu),
    `outward` ven (dál po asymptotické dráze, stejný směr jako
    `asymptote_segments`).

    `flip_direction`: pokud True, prohodí, který směr je `inward`/`outward`
    (kdyby automatická orientace neseděla s tím, co čekáš).
    `length`: délka vykreslených vektorů (default stejná jako u
    `asymptote_segments` - polovina "poloměru" řezného polygonu).

    Vrací seznam dvou `TangentVectors(inward, outward)` (jeden na endpoint;
    pořadí odpovídá `hyperbola_points` - nejdřív nu_neg konec, pak nu_pos),
    kde `inward`/`outward` jsou pole tvaru (2, 3) - start (bod na hraně
    krychle) a konec vektoru. Prázdný seznam, pokud rovina krychli neřeže.
    """
    delta = np.radians(deflection_deg)
    e = 1.0 / np.sin(delta / 2.0)
    periapsis = _resolve_periapsis(e, periapsis, impact_parameter)
    nu_inf = np.arccos(-1.0 / e)
    a = periapsis / (e - 1.0)
    p = a * (e ** 2 - 1.0)

    e_u, e_v, _ = plane_basis(z_rotation_deg, y_tilt_deg)
    if periapsis_rotation_deg:
        e_u, e_v = _rotate_in_plane(e_u, e_v, periapsis_rotation_deg)
    polygon = _box_polygon_local(z_rotation_deg, y_tilt_deg, e_u, e_v)
    if polygon is None:
        return []

    if length is None:
        length = 0.5 * np.max(np.linalg.norm(polygon, axis=1))

    results = []
    for sign in (-1, +1):
        nu_edge = _clip_nu_to_polygon(polygon, e, p, sign, nu_inf)
        r = p / (1.0 + e * np.cos(nu_edge))
        outward_local = _outward_tangent_local(e, p, nu_edge, sign)
        inward_local = -outward_local
        if flip_direction:
            inward_local, outward_local = outward_local, inward_local

        point_local = np.array([r * np.cos(nu_edge), r * np.sin(nu_edge)])

        def to_3d(vec_local, point_local=point_local):
            start = point_local[0] * e_u + point_local[1] * e_v
            end_local = point_local + length * vec_local
            end = end_local[0] * e_u + end_local[1] * e_v
            return np.array([start, end])

        results.append(TangentVectors(inward=to_3d(inward_local), outward=to_3d(outward_local)))

    return results


def set_tangent(tangent_lines, index, **kwargs):
    """Nastaví vlastnosti (color, linewidth, alpha, linestyle, ...) na tečném
    vektoru s daným indexem. `tangent_lines` je seznam vrácený z
    `plot_hyperbola` (druhá položka návratové n-tice). Vrací upravenou
    linku (Line3D).
    """
    line = tangent_lines[index]
    line.set(**kwargs)
    return line


def _resolve_periapsis(e, periapsis, impact_parameter):
    """Vyřeší měřítko trajektorie - zadá se buď `periapsis`, nebo `impact_parameter`
    (vzájemně se vylučují, jsou svázané přes excentricitu `e`), nebo ani jedno
    (pak `periapsis=1.0` default). Vrací periapsis vzdálenost.

    Vztah: impact_parameter = periapsis * sqrt((e+1)/(e-1)) - `impact_parameter`
    je kolmá vzdálenost ohniska od přímky, po které by trajektorie letěla bez
    vychýlení (asymptota), `periapsis` je vzdálenost skutečného nejbližšího přiblížení.
    """
    if periapsis is not None and impact_parameter is not None:
        raise ValueError("zadej jen jedno z: periapsis, impact_parameter (jsou svázané, druhé se dopočítá)")
    if periapsis is None and impact_parameter is None:
        return 1.0
    if impact_parameter is not None:
        return impact_parameter * np.sqrt((e - 1.0) / (e + 1.0))
    return periapsis


def hyperbola_points(deflection_deg, z_rotation_deg, y_tilt_deg, periapsis=None,
                      impact_parameter=None, n_points=400, periapsis_rotation_deg=0.0):
    """Body hyperbolické trajektorie s ohniskem v počátku (0, 0, 0), ořezané
    přesně tam, kde trajektorie protne hranici řezu krychle (viz
    `cube_section.cube_cross_section`) - tedy hranu řezného polygonu, ne
    nějakou libovolnou mez.

    Parametry:
      - `deflection_deg`: deflekční (rozptylový) úhel δ v rovině trajektorie -
        úhel mezi vstupní a výstupní asymptotou. Určuje tvar (excentricitu)
        hyperboly přes e = 1 / sin(δ/2).
      - `z_rotation_deg`: azimut roviny trajektorie - úhel průmětu do roviny
        xy měřený od osy x (viz `plane_basis`). Zároveň je to i azimut roviny
        řezu krychle, kterou se trajektorie ořeže.
      - `y_tilt_deg`: náklon roviny trajektorie (i řezu krychle) mimo rovinu xy.
      - `periapsis`: vzdálenost nejbližšího přiblížení k ohnisku (measítko
        hyperboly). Musí ležet uvnitř řezného polygonu krychle (jinak `ValueError`).
      - `impact_parameter`: alternativa k `periapsis` - kolmá vzdálenost ohniska
        od nevychýlené (asymptotické) dráhy. Zadej právě jedno z `periapsis`/
        `impact_parameter`; pokud ani jedno, default je `periapsis=1.0`.
      - `n_points`: počet bodů trajektorie.
      - `periapsis_rotation_deg`: argument periapsia - natočení osy hyperboly
        (směru k periapsiu) v rámci její vlastní roviny, nezávisle na
        `z_rotation_deg`/`y_tilt_deg` (ty určují jen orientaci roviny jako
        celku, ne kam v ní míří osa hyperboly). Při 0 (default) míří
        periapsium přesně ve směru `e_u` z `plane_basis` - tj. přesně v tom
        promítnutém směru "od x", jak to bylo doteď. Kladná hodnota otáčí
        periapsium od `e_u` k `e_v` (stejný smysl jako `z_rotation_deg` kolem z).

    Vrací pole bodů tvaru (n_points, 3).
    """
    delta = np.radians(deflection_deg)
    e = 1.0 / np.sin(delta / 2.0)  # e > 1 pro hyperbolu (deflection_deg v (0, 180))
    periapsis = _resolve_periapsis(e, periapsis, impact_parameter)

    nu_inf = np.arccos(-1.0 / e)  # true anomaly asymptot
    a = periapsis / (e - 1.0)
    p = a * (e ** 2 - 1.0)  # semi-latus rectum

    e_u, e_v, _ = plane_basis(z_rotation_deg, y_tilt_deg)
    if periapsis_rotation_deg:
        e_u, e_v = _rotate_in_plane(e_u, e_v, periapsis_rotation_deg)
    polygon = _box_polygon_local(z_rotation_deg, y_tilt_deg, e_u, e_v)

    if polygon is None:
        nu_pos, nu_neg = nu_inf * 0.97, -nu_inf * 0.97  # rovina krychli neřeže - fallback
    else:
        nu_pos = _clip_nu_to_polygon(polygon, e, p, +1, nu_inf)
        nu_neg = _clip_nu_to_polygon(polygon, e, p, -1, nu_inf)

    nu = np.linspace(nu_neg, nu_pos, n_points)
    r = p / (1.0 + e * np.cos(nu))

    x_local = r * np.cos(nu)  # periapsium (nu=0) leží na +e_u ve vzdálenosti `periapsis`
    y_local = r * np.sin(nu)

    return x_local[:, None] * e_u[None, :] + y_local[:, None] * e_v[None, :]


# --- hyperbolická Keplerova rovnice (true anomaly <-> čas) ---------------

def _hyperbolic_anomaly_from_nu(nu, e):
    """True anomaly ν -> hyperbolická excentrická anomálie F."""
    return 2.0 * np.arctanh(np.sqrt((e - 1.0) / (e + 1.0)) * np.tan(nu / 2.0))


def _nu_from_hyperbolic_anomaly(F, e):
    """Hyperbolická excentrická anomálie F -> true anomaly ν (inverze k výše)."""
    return 2.0 * np.arctan(np.sqrt((e + 1.0) / (e - 1.0)) * np.tanh(F / 2.0))


def _mean_anomaly_from_F(F, e):
    """Hyperbolická Keplerova rovnice: F -> mean anomaly M = e*sinh(F) - F."""
    return e * np.sinh(F) - F


def _solve_hyperbolic_kepler(M, e, tol=1e-12, max_iter=100):
    """Inverze hyperbolické Keplerovy rovnice: M -> F (Newton-Raphson).

    Počáteční odhad podle Prussing & Conway; kvadratická konvergence, v
    praxi stačí pár iterací.
    """
    F = 0.0 if M == 0.0 else np.sign(M) * np.log(2.0 * abs(M) / e + 1.8)
    for _ in range(max_iter):
        f = e * np.sinh(F) - F - M
        fp = e * np.cosh(F) - 1.0
        dF = f / fp
        F -= dF
        if abs(dF) < tol:
            break
    return F


def _mean_motion(mu, a):
    """Střední pohyb n = sqrt(mu / a^3) (`a` = periapsis/(e-1), kladné měřítko)."""
    return np.sqrt(mu / a ** 3)


def flight_time_between_intersections(deflection_deg, z_rotation_deg, y_tilt_deg, periapsis=None,
                                       impact_parameter=None, periapsis_rotation_deg=0.0, mu=1.0):
    """Čas průletu mezi 1. (vstupním) a 2. (výstupním) průsečíkem trajektorie
    s řezným polygonem krychle - přes hyperbolickou Keplerovu rovnici.

    `mu`: gravitační parametr (GM) centrálního tělesa v ohnisku - určuje
    měřítko času; default 1.0 ("přirozené" jednotky).

    Vrací `FlightTime(dt, t1, t2, nu1, nu2)`:
      - `dt`: čas průletu mezi průsečíky (= t2 - t1)
      - `t1`, `t2`: čas od průchodu periapsiem k jednotlivým průsečíkům
        (obvykle t1 < 0 <= t2, periapsium je "čas 0")
      - `nu1`, `nu2`: true anomaly obou průsečíků (stejné jako nu_neg, nu_pos
        v `hyperbola_points`)
    """
    delta = np.radians(deflection_deg)
    e = 1.0 / np.sin(delta / 2.0)
    periapsis = _resolve_periapsis(e, periapsis, impact_parameter)
    a = periapsis / (e - 1.0)
    p = a * (e ** 2 - 1.0)
    nu_inf = np.arccos(-1.0 / e)

    e_u, e_v, _ = plane_basis(z_rotation_deg, y_tilt_deg)
    if periapsis_rotation_deg:
        e_u, e_v = _rotate_in_plane(e_u, e_v, periapsis_rotation_deg)
    polygon = _box_polygon_local(z_rotation_deg, y_tilt_deg, e_u, e_v)
    if polygon is None:
        raise ValueError("rovina neřeže krychli - není mezi čím počítat čas průletu")

    nu1 = _clip_nu_to_polygon(polygon, e, p, -1, nu_inf)
    nu2 = _clip_nu_to_polygon(polygon, e, p, +1, nu_inf)

    n_mean = _mean_motion(mu, a)
    M1 = _mean_anomaly_from_F(_hyperbolic_anomaly_from_nu(nu1, e), e)
    M2 = _mean_anomaly_from_F(_hyperbolic_anomaly_from_nu(nu2, e), e)
    t1, t2 = M1 / n_mean, M2 / n_mean

    return FlightTime(dt=t2 - t1, t1=t1, t2=t2, nu1=nu1, nu2=nu2)


def equal_time_points(deflection_deg, z_rotation_deg, y_tilt_deg, n, periapsis=None,
                       impact_parameter=None, periapsis_rotation_deg=0.0, mu=1.0):
    """`n` bodů trajektorie rovnoměrně rozestavených v ČASE (ne v úhlu ν) mezi
    1. a 2. průsečíkem s řezným polygonem krychle (viz
    `flight_time_between_intersections`). Blízko periapsia letí objekt
    rychleji, takže tam vyjdou body řidší, u krajů (pomalejší pohyb) hustší -
    na rozdíl od `hyperbola_points`, který je rovnoměrný v ν.

    `mu`: gravitační parametr, viz `flight_time_between_intersections`.

    Vrací (points, tangents, speeds):
      - `points`: pole bodů tvaru (n, 3)
      - `tangents`: jednotkové vektory směru letu (rostoucí ν = směr času)
        tvaru (n, 3)
      - `speeds`: skalární rychlost |v| v každém bodě, tvaru (n,) (vis-viva:
        v = sqrt(mu*(2/r + 1/a)))
    """
    delta = np.radians(deflection_deg)
    e = 1.0 / np.sin(delta / 2.0)
    periapsis = _resolve_periapsis(e, periapsis, impact_parameter)
    a = periapsis / (e - 1.0)
    p = a * (e ** 2 - 1.0)

    e_u, e_v, _ = plane_basis(z_rotation_deg, y_tilt_deg)
    if periapsis_rotation_deg:
        e_u, e_v = _rotate_in_plane(e_u, e_v, periapsis_rotation_deg)

    ft = flight_time_between_intersections(deflection_deg, z_rotation_deg, y_tilt_deg,
                                            periapsis=periapsis, impact_parameter=impact_parameter,
                                            periapsis_rotation_deg=periapsis_rotation_deg, mu=mu)

    n_mean = _mean_motion(mu, a)
    ts = np.linspace(ft.t1, ft.t2, n)
    Ms = ts * n_mean

    Fs = np.array([_solve_hyperbolic_kepler(M, e) for M in Ms])
    nus = _nu_from_hyperbolic_anomaly(Fs, e)

    rs = p / (1.0 + e * np.cos(nus))
    x_local = rs * np.cos(nus)
    y_local = rs * np.sin(nus)
    points = x_local[:, None] * e_u[None, :] + y_local[:, None] * e_v[None, :]

    # sign=+1 vždy - ν roste s časem podél celé trajektorie (h = konst. > 0),
    # takže "+tečna" je vždy skutečný směr letu, ne jen "ven" jako u endpointů
    tangent_dirs_local = np.array([_outward_tangent_local(e, p, nu, +1) for nu in nus])
    tangents = tangent_dirs_local[:, 0:1] * e_u[None, :] + tangent_dirs_local[:, 1:2] * e_v[None, :]

    speeds = np.sqrt(mu * (2.0 / rs + 1.0 / a))

    return points, tangents, speeds


_DEFAULT_TANGENT_KWARGS = dict(linewidth=2, arrow_length_ratio=0.3)


def plot_hyperbola(elev, azim, deflection_deg, z_rotation_deg, y_tilt_deg, ax=None,
                    periapsis=None, impact_parameter=None, color="tab:blue",
                    show_focus=True, show_periapsis=True, show_asymptotes=True,
                    show_endpoints=True, periapsis_rotation_deg=0.0,
                    show_tangents=False, flip_tangent_direction=False, tangent_kwargs=None,
                    show_asymptotes_crossing=False, fit_axes_to_content=None,
                    show_intersection_labels=False, intersection_labels=None,
                    show_basis=False, basis_kwargs=None, basis_length=None,
                    show_equal_time_points=False, n_equal_time_points=10, mu=1.0,
                    equal_time_tangent_scale=1.0, equal_time_point_kwargs=None,
                    equal_time_line_kwargs=None, equal_time_tangent_kwargs=None):
    """Vykreslí hyperbolickou trajektorii (viz `hyperbola_points`), od kraje
    řezného polygonu krychle po druhý kraj.

    `elev`/`azim` nastaví 3D pohled stejně jako `Axes3D.view_init`. Zadej
    právě jedno z `periapsis`/`impact_parameter` (viz `hyperbola_points`).
    `periapsis_rotation_deg` viz `hyperbola_points` - natočení osy hyperboly
    v rámci její roviny.
    Pokud `show_asymptotes` je True (default), dokreslí i obě asymptoty
    (viz `asymptote_segments`) ve správném matematickém směru, jako krátký
    úsek vystředěný blízko krychle (žádné zalomení, ale defaultně se
    NEPROTNOU - skutečný průsečík/střed hyperboly bývá daleko mimo krychli).
    Pokud chceš vidět i jejich skutečný průsečík, dej
    `show_asymptotes_crossing=True` - POZOR, pohled se pak může muset hodně
    oddálit a krychle bude v obrázku malá (proto to není default).
    `fit_axes_to_content`: pokud None (default), meze os se roztáhnou jen
    když `show_asymptotes_crossing=True` (jinak zůstanou tak, jak je
    nastavila krychle); vynuceně True/False to přepíše.
    Pokud `show_endpoints` je True (default), zvýrazní oba koncové body
    trajektorie (tam, kde opouští krychli).
    Pokud `show_tangents` je True (default False), dokreslí jednu šipku na
    endpoint jako skutečnou 3D šipku (`Axes3D.quiver`, viz `endpoint_tangents`):
    na vstupním bodě (nu_neg) šipku dovnitř, na výstupním (nu_pos) šipku ven -
    tedy jedna jde dovnitř, druhá ven. `flip_tangent_direction` prohodí, který
    směr se na kterém konci kreslí. `tangent_kwargs` (dict, volitelné) se
    předá přímo do `ax.quiver(...)` pro OBĚ šipky - přebije defaulty
    (`linewidth=2`, `arrow_length_ratio=0.3`); pokud v něm zadáš `color`,
    přebije i výchozí barvy (jinak dovnitř="lime", ven="crimson").

    Pokud `show_intersection_labels` je True (default False), popíše oba
    koncové body textem - `intersection_labels` (dvojice řetězců, default
    `("P1", "P2")`) určuje jména.

    Pokud `show_basis` je True (default False), vykreslí v ohnisku bázi
    roviny trajektorie jako 3 šipky: periapsium (`e_u`), normálu roviny
    (`n`) a 3. kolmý vektor (`e_v`) - viz `plane_basis`. `basis_kwargs`
    (dict) se předá do `ax.quiver(...)` pro všechny tři; `basis_length`
    určí jejich délku (default stejná jako u tečen).

    Pokud `show_equal_time_points` je True (default False), spočte a
    vykreslí `n_equal_time_points` bodů trajektorie rovnoměrně rozestavených
    v ČASE mezi oběma průsečíky (viz `equal_time_points`, řeší hyperbolickou
    Keplerovu rovnici pro daný gravitační parametr `mu`), propojené
    tečkovanou čárou, a v každém bodě tečný vektor směru letu škálovaný
    podle lokální rychlosti (rychlejší úseky = delší šipka) - `equal_time_tangent_scale`
    je globální násobič délky všech těchto šipek navíc.
    `equal_time_point_kwargs`/`equal_time_line_kwargs`/`equal_time_tangent_kwargs`
    (dict, volitelné) stylují body/spojnici/šipky (viz `ax.scatter`/`ax.plot`/`ax.quiver`).

    Vrací (points, tangent_lines, equal_time):
      - `points`: pole bodů trajektorie (stejné jako `hyperbola_points`).
      - `tangent_lines`: seznam nakreslených šipek (Line3DCollection, prázdný
        pokud `show_tangents=False`) - použij se `set_tangent(tangent_lines, index, ...)`.
      - `equal_time`: `None`, pokud `show_equal_time_points=False`, jinak
        `EqualTimeVisualization(points, tangents, speeds, tangent_arrows,
        point_artist, line_artist)` - `tangent_arrows` jde upravovat stejně
        přes `set_tangent(equal_time.tangent_arrows, index, ...)`.
    """
    points = hyperbola_points(deflection_deg, z_rotation_deg, y_tilt_deg,
                               periapsis=periapsis, impact_parameter=impact_parameter,
                               periapsis_rotation_deg=periapsis_rotation_deg)

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")

    # viz stejná poznámka v cube_section.plot_cube_cross_section - bez tohohle
    # Axes3D ignoruje ručně nastavené zorder a řadí si vykreslování sám
    ax.computed_zorder = False

    extent_points = [points]  # sbírá se vše, co má být vidět - podle toho se na konci roztáhnou meze os

    ax.plot(points[:, 0], points[:, 1], points[:, 2], color=color, linewidth=2, zorder=3.0)

    if show_endpoints:
        ends = np.array([points[0], points[-1]])
        ax.scatter(ends[:, 0], ends[:, 1], ends[:, 2], color="magenta", s=60,
                   edgecolor="black", linewidth=1, zorder=3.3, label="konec trajektorie (hrana krychle)")

    if show_intersection_labels:
        default_labels = (
            r"$(\mathbf{r}_{\mathrm{in}}, \mathbf{v}_{\mathrm{in}})$",
            r"$(\mathbf{r}_{\mathrm{out}}, \mathbf{v}_{\mathrm{out}})$",
        )
        labels = intersection_labels if intersection_labels is not None else default_labels
        for label, pt in zip(labels, (points[0], points[-1])):
            ax.text(pt[0], pt[1], pt[2], f"  {label}", color="black", fontsize=12, zorder=3.4)

    if show_asymptotes:
        for seg in asymptote_segments(deflection_deg, z_rotation_deg, y_tilt_deg,
                                       periapsis=periapsis, impact_parameter=impact_parameter,
                                       periapsis_rotation_deg=periapsis_rotation_deg,
                                       show_crossing=show_asymptotes_crossing):
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color, linewidth=2,
                    linestyle="--", alpha=0.9, zorder=3.0, label="asymptota")
            extent_points.append(seg)

    # spočte se dřív než show_tangents, aby endpoint šipky mohly převzít stejné
    # rychlostní škálování jako ekvičasové body (viz níže) - a aby ekvičasové
    # body mohly přeskočit svůj 1. a poslední bod (ty už kreslí show_tangents)
    equal_time = None
    if show_equal_time_points:
        et_points, et_tangents, et_speeds = equal_time_points(
            deflection_deg, z_rotation_deg, y_tilt_deg, n_equal_time_points,
            periapsis=periapsis, impact_parameter=impact_parameter,
            periapsis_rotation_deg=periapsis_rotation_deg, mu=mu)

        pk = dict(color="darkviolet", s=25, zorder=3.1, label="ekvičasové body")
        pk.update(equal_time_point_kwargs or {})
        point_artist = ax.scatter(et_points[:, 0], et_points[:, 1], et_points[:, 2], **pk)

        lk = dict(color="darkviolet", linewidth=1, linestyle=":", alpha=0.8, zorder=3.0,
                  label="ekvičasové body - spojnice")
        lk.update(equal_time_line_kwargs or {})
        line_artist, = ax.plot(et_points[:, 0], et_points[:, 1], et_points[:, 2], **lk)

        # délka šipky = základ (box-relativní) * (rychlost / max. rychlost) * globální škála -
        # rychlejší úseky mají delší šipku ("adekvátní" natažení podle rychlosti)
        base_len = 0.3 * np.max(np.abs(points))
        max_speed = np.max(et_speeds)
        speed_scale = et_speeds / max_speed
        tk_et = dict(_DEFAULT_TANGENT_KWARGS)
        tk_et.update(equal_time_tangent_kwargs or {})
        tk_et.setdefault("color", "darkviolet")

        # 1. a poslední bod se NEKRESLÍ - ty už mají vlastní šipku od show_tangents
        # (viz níže), jen se stejným škálováním podle rychlosti, ať na sebe navazují
        equal_time_tangent_arrows = []
        for i in range(1, len(et_points) - 1):
            d = et_tangents[i] * base_len * speed_scale[i] * equal_time_tangent_scale
            arrow = ax.quiver(et_points[i, 0], et_points[i, 1], et_points[i, 2],
                               d[0], d[1], d[2], zorder=3.2, **tk_et)
            equal_time_tangent_arrows.append(arrow)

        extent_points.append(et_points)
        equal_time = EqualTimeVisualization(
            points=et_points, tangents=et_tangents, speeds=et_speeds,
            tangent_arrows=equal_time_tangent_arrows,
            point_artist=point_artist, line_artist=line_artist)

    tangent_lines = []
    if show_tangents:
        tk_base = dict(_DEFAULT_TANGENT_KWARGS)
        tk_base.update(tangent_kwargs or {})
        tangents = endpoint_tangents(deflection_deg, z_rotation_deg, y_tilt_deg,
                                      periapsis=periapsis, impact_parameter=impact_parameter,
                                      periapsis_rotation_deg=periapsis_rotation_deg,
                                      flip_direction=flip_tangent_direction)
        # jedna šipka na endpoint - vstupní bod (nu_neg) dovnitř, výstupní (nu_pos) ven
        per_endpoint = [("inward", "lime", "tečna dovnitř (vstup)"),
                         ("outward", "crimson", "tečna ven (výstup)")]
        # rychlosti přesně na obou koncích, stejný vzorec (vis-viva) jako v equal_time_points -
        # ať šipky na koncích mají stejné škálování jako ty (nekreslené) ekvičasové na okrajích
        endpoint_speeds = None
        if equal_time is not None:
            delta = np.radians(deflection_deg)
            e = 1.0 / np.sin(delta / 2.0)
            periapsis_r = _resolve_periapsis(e, periapsis, impact_parameter)
            a_ = periapsis_r / (e - 1.0)
            r_ends = np.linalg.norm(np.array([points[0], points[-1]]), axis=1)
            endpoint_speeds = np.sqrt(mu * (2.0 / r_ends + 1.0 / a_))

        for i, (tv, (attr, default_color, vec_label)) in enumerate(zip(tangents, per_endpoint)):
            vec = getattr(tv, attr)
            tk = dict(tk_base)
            tk.setdefault("color", default_color)
            start = vec[0]
            direction = vec[1] - vec[0]
            direction /= np.linalg.norm(direction)
            if endpoint_speeds is not None:
                length = base_len * (endpoint_speeds[i] / max_speed) * equal_time_tangent_scale
            else:
                length = np.linalg.norm(vec[1] - vec[0])
            d = direction * length
            arrow = ax.quiver(start[0], start[1], start[2], d[0], d[1], d[2],
                               zorder=3.2, label=vec_label, **tk)
            tangent_lines.append(arrow)

    if show_focus:
        ax.scatter([0], [0], [0], color="black", s=40, zorder=3.1, label="ohnisko")

    if show_periapsis:
        delta = np.radians(deflection_deg)
        e = 1.0 / np.sin(delta / 2.0)
        resolved_periapsis = _resolve_periapsis(e, periapsis, impact_parameter)
        e_u, e_v, _ = plane_basis(z_rotation_deg, y_tilt_deg)
        if periapsis_rotation_deg:
            e_u, e_v = _rotate_in_plane(e_u, e_v, periapsis_rotation_deg)
        p_point = resolved_periapsis * e_u
        ax.scatter(*p_point, color="red", s=30, zorder=3.1, label="periapsium")
        ax.text(p_point[0], p_point[1], p_point[2], r"  $\mathbf{p}$",
                color="red", fontsize=12, zorder=3.4)

    if show_basis:
        e_u, e_v, n = plane_basis(z_rotation_deg, y_tilt_deg)
        if periapsis_rotation_deg:
            e_u, e_v = _rotate_in_plane(e_u, e_v, periapsis_rotation_deg)
        b_length = basis_length if basis_length is not None else 0.5 * np.max(np.abs(points))
        bk_base = dict(_DEFAULT_TANGENT_KWARGS)
        bk_base.update(basis_kwargs or {})
        basis_vectors = (
            (e_u, "darkorange", "báze: periapsium", r"$\hat{\mathbf{p}}$"),
            (n, "purple", "báze: normála roviny", r"$\hat{\mathbf{h}}$"),
            (e_v, "teal", "báze: 3. kolmý vektor", r"$\hat{\mathbf{b}}$"),
        )
        for vec, default_color, vec_label, text_label in basis_vectors:
            bk = dict(bk_base)
            bk.setdefault("color", default_color)
            d = vec * b_length
            ax.quiver(0, 0, 0, d[0], d[1], d[2], zorder=3.2, label=vec_label, **bk)
            ax.text(d[0], d[1], d[2], f"  {text_label}", color=bk["color"], fontsize=13, zorder=3.4)
            extent_points.append(np.array([[0.0, 0.0, 0.0], d]))

    # meze os roztáhnout jen když se to vyloženě chce (typicky spolu s
    # show_asymptotes_crossing=True, kdy asymptoty sahají až ke skutečnému,
    # často vzdálenému středu hyperboly) - jinak zůstává pohled tak, jak ho
    # nastavila krychle, ať se v obrázku neztratí.
    do_fit = fit_axes_to_content if fit_axes_to_content is not None else show_asymptotes_crossing
    if do_fit:
        needed_extent = np.max(np.abs(np.concatenate(extent_points, axis=0))) * 1.05
        cur_extent = np.max(np.abs(np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])))
        extent = max(needed_extent, cur_extent)
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_zlim(-extent, extent)

    ax.set_proj_type("ortho")  # perspektiva by rovinné útvary opticky křivila
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 1))

    return points, tangent_lines, equal_time


def plot_cube_and_hyperbola(elev, azim, deflection_deg, z_rotation_deg, y_tilt_deg, ax=None,
                             cube_kwargs=None, hyperbola_kwargs=None):
    """Vykreslí krychli i hyperbolu na jednu společnou rovinu zadanou jednou
    (`z_rotation_deg`, `y_tilt_deg`) - tj. hyperbola "si vezme" řez krychle
    (specifický moment hybnosti/normálu roviny) z téhož zadání, místo aby se
    tytéž dva úhly musely zadávat zvlášť do dvou volání a ručně je držet
    v synchronu.

    `cube_kwargs`/`hyperbola_kwargs` (dict, volitelné) se předají do
    `cube_section.plot_cube_cross_section`, resp. `plot_hyperbola` (např.
    `legend=False`, `periapsis=...`, `color=...`, `show_tangents=True`).
    Vrací (intersections, segments, lines, hyperbola_points, tangent_lines,
    equal_time) - první tři viz `cube_section.plot_cube_cross_section`,
    poslední tři viz `plot_hyperbola`.
    """
    import cube_section as cs

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")

    intersections, segments, lines = cs.plot_cube_cross_section(
        elev, azim, z_rotation_deg, y_tilt_deg, ax=ax, **(cube_kwargs or {}))
    points, tangent_lines, equal_time = plot_hyperbola(
        elev, azim, deflection_deg, z_rotation_deg, y_tilt_deg, ax=ax, **(hyperbola_kwargs or {}))

    return intersections, segments, lines, points, tangent_lines, equal_time


if __name__ == "__main__":
    fig = plt.figure(figsize=(12, 4))

    params = [(20, -60, 60, 0, 0), (20, -60, 60, 20, 40), (20, -60, 120, 45, 70)]
    for i, (elev, azim, deflection, z_rot, y_tilt) in enumerate(params, start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        plot_hyperbola(elev, azim, deflection, z_rot, y_tilt, ax=ax)
        ax.set_title(f"δ={deflection}°, z_rot={z_rot}°, y_tilt={y_tilt}°")

    fig.tight_layout()
    fig.savefig("hyperbola_test.png", dpi=110)
    print("ok")
