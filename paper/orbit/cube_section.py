"""Řez krychle [-1,1]^3 rovinou procházející počátkem."""

import itertools
from collections import namedtuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

CUBE_VERTICES = [np.array(v, dtype=float) for v in itertools.product([-1.0, 1.0], repeat=3)]

CUBE_EDGES = [
    (a, b)
    for i, a in enumerate(CUBE_VERTICES)
    for b in CUBE_VERTICES[i + 1:]
    if np.count_nonzero(a != b) == 1
]

Segment = namedtuple("Segment", ["intersection", "vertex"])
EdgeCut = namedtuple("EdgeCut", ["front", "back"])


def _round_point(p, ndigits=9):
    return tuple(round(float(c), ndigits) for c in p)


def plane_normal(z_rotation_deg, y_tilt_deg):
    """Normála roviny procházející počátkem (0, 0, 0).

    Konstrukce: základní vodorovná rovina z=0 (normála (0,0,1)) se nejdřív
    nakloní o `y_tilt_deg` (0-90°) kolem osy y, a výsledek se pak otočí
    o `z_rotation_deg` (0-45°) kolem osy z - z-rotace tak mění jen
    azimutální směr náklonu.
    """
    theta = np.radians(y_tilt_deg)
    phi = np.radians(z_rotation_deg)

    n = np.array([np.sin(theta), 0.0, np.cos(theta)])

    Rz = np.array([
        [np.cos(phi), -np.sin(phi), 0.0],
        [np.sin(phi), np.cos(phi), 0.0],
        [0.0, 0.0, 1.0],
    ])
    return Rz @ n


def cube_cross_section(z_rotation_deg, y_tilt_deg):
    """Spočte řez krychle s vrcholy (+-1,+-1,+-1) rovinou danou funkcí `plane_normal`.

    Vrací (intersections, segments):
      - intersections: set průsečíků roviny s hranami krychle.
      - segments: set dvojic `EdgeCut(front, back)` - pro každou protnutou
        hranu dvě úsečky od průsečíku k oběma původním vrcholům té hrany.
        `front` je ta část, jejíž vrchol leží na straně kladné normály
        roviny, `back` na straně záporné. Každá strana je `Segment(intersection, vertex)`.
    """
    n = plane_normal(z_rotation_deg, y_tilt_deg)

    intersections = set()
    segments = set()

    for a, b in CUBE_EDGES:
        na, nb = n @ a, n @ b
        denom = nb - na
        if abs(denom) < 1e-12:
            continue  # hrana rovnoběžná s rovinou
        t = -na / denom
        if t < -1e-9 or t > 1 + 1e-9:
            continue  # průsečík mimo úsečku hrany
        t = min(max(t, 0.0), 1.0)
        p = a + t * (b - a)
        p_r = _round_point(p)
        intersections.add(p_r)

        front_vertex, back_vertex = (a, b) if na >= 0 else (b, a)
        segments.add(EdgeCut(
            front=Segment(p_r, _round_point(front_vertex)),
            back=Segment(p_r, _round_point(back_vertex)),
        ))

    return intersections, segments


def camera_view_direction(elev, azim):
    """Jednotkový vektor od počátku směrem ke kameře, ve stejné konvenci jako `Axes3D.view_init`."""
    elev_r, azim_r = np.radians(elev), np.radians(azim)
    return np.array([
        np.cos(elev_r) * np.cos(azim_r),
        np.cos(elev_r) * np.sin(azim_r),
        np.sin(elev_r),
    ])


# Celkové pořadí vrstev (zezadu dopředu): far hrany krychle (1) -> řezná
# plocha (2) -> hyperbola a její body/šipky/popisky (3.0-3.4, viz hyperbola.py)
# -> near hrany krychle úplně navrch (4), vždy viditelné přes cokoliv pod nimi.
# NEAR = polovina bližší kameře (plná čára, plná krytí, vykreslí se poslední/navrch)
# FAR  = polovina za rovinou z pohledu kamery (čárkovaná, průhlednější, vykreslí se první)
_NEAR_STYLE = dict(alpha=1.0, linestyle="-", zorder=4)
_FAR_STYLE = dict(alpha=0.35, linestyle="--", zorder=1)

# barvy nerozříznutých hran krychle - zvlášť pro near a zvlášť pro far stranu
_NEAR_EDGE_COLOR = "red"
_FAR_EDGE_COLOR = "green"


def _filled_mesh_in_polygon(poly, u, v, centroid, resolution):
    """Vyplní konvexní polygon `poly` (body (k,3), v rovině s lokální bází
    `u`, `v` a `centroid`) jemnou trojúhelníkovou sítí - `resolution` x
    `resolution` mřížka bodů uvnitř polygonu (plus jeho vlastní vrcholy pro
    čistý okraj), triangulovaná v LOKÁLNÍCH (u, v) souřadnicích (nezávisle
    na natočení pohledu).

    Vrací (x, y, z, triangles) pro `Axes3D.plot_trisurf`.
    """
    local = np.column_stack([(poly - centroid) @ u, (poly - centroid) @ v])
    path = Path(local)

    lo, hi = local.min(axis=0), local.max(axis=0)
    grid_u, grid_v = np.meshgrid(
        np.linspace(lo[0], hi[0], resolution), np.linspace(lo[1], hi[1], resolution))
    grid_pts = np.column_stack([grid_u.ravel(), grid_v.ravel()])
    grid_pts = grid_pts[path.contains_points(grid_pts, radius=1e-9)]

    all_local = np.vstack([local, grid_pts])  # vrcholy polygonu první - čistý okraj
    triangulation = mtri.Triangulation(all_local[:, 0], all_local[:, 1])

    all_3d = centroid + all_local[:, 0:1] * u[None, :] + all_local[:, 1:2] * v[None, :]
    return all_3d[:, 0], all_3d[:, 1], all_3d[:, 2], triangulation.triangles


def _project_to_pixels(ax, pts3d):
    """Promítne body (N,3) do pixelových souřadnic aktuálního 3D pohledu
    (`ax.get_proj()` musí odpovídat FINÁLNÍMU nastavení pohledu/limitů -
    volat až po `view_init`/`set_xlim`/... ). Vrací pole (N, 2) v pixelech
    (osa y roste NAHORU, stejně jako `ax.transData`)."""
    M = ax.get_proj()
    out = np.empty((len(pts3d), 2))
    for i, p in enumerate(pts3d):
        x2, y2, _ = proj3d.proj_transform(p[0], p[1], p[2], M)
        out[i] = ax.transData.transform((x2, y2))
    return out


def _composite_gradient_plane(ax, poly, cmap, plane_alpha, far_artists, supersample=3):
    """Skutečně průhledná (bez švů) barevná plocha podle Z - obchází mplot3d
    limitaci, že skutečná alpha průhlednost na trojúhelníkové síti vytváří
    viditelné švy (každý trojúhelník se kreslí a prolíná zvlášť).

    Postup: `far_artists` (věci, co mají být VIDĚT SKRZ plochu) se už musí
    být nakreslené v `ax`. Tahle funkce vykreslí aktuální stav `ax`, ořízne
    pixelový buffer na bounding box osy `ax`, spočte pro polygon `poly`
    (jeho rovina je vzhledem k ortografické projekci PŘESNĚ afinní funkcí
    pixelu -> Z) barevný gradient a naalfa-blendne ho do ořezu čistě
    v numpy (jeden průchod, žádné prolínání mnoha překrývajících se
    trojúhelníků = žádné švy). Pak `far_artists` z `ax` odstraní (jsou už
    "zapečené" v obrázku) a ořez zobrazí přes `ax.inset_axes(transform=ax.transAxes)`.

    DŮLEŽITÉ: na rozdíl od `fig.figimage` (pevné pixely figury) je pozice
    `inset_axes` vázaná na `ax.transAxes`, takže se přepočítává dynamicky
    podle AKTUÁLNÍ pozice `ax` při každém překreslení - obrázek tak
    zůstane zarovnaný, i když se layout později změní (`tight_layout`,
    přidání dalších subplotů, resize, ...).

    `supersample`: zachycení proběhne při `fig.dpi * supersample` (pak se DPI
    vrátí zpět) - jinak by "zapečená" far vrstva byla rastr ve fixním
    (nízkém) rozlišení a při přiblížení/vyšším DPI výstupu by byla vidět
    pixelace/"zrnitost" (na rozdíl od živých, vektorových near hran, které
    ostré zůstávají vždy).

    Vrací (min_z, max_z) pro případný colorbar.
    """
    fig = ax.figure
    original_dpi = fig.dpi
    fig.dpi = original_dpi * supersample
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = ax.get_window_extent(renderer)  # bounding box osy v pixelech, aktuální (zvětšené) rozlišení

    full_buf = np.asarray(fig.canvas.buffer_rgba())
    H_fig, W_fig = full_buf.shape[0], full_buf.shape[1]
    xi0, xi1 = int(round(bbox.x0)), int(round(bbox.x1))
    yi0, yi1 = int(round(H_fig - bbox.y1)), int(round(H_fig - bbox.y0))
    xi0, xi1 = max(0, xi0), min(W_fig, xi1)
    yi0, yi1 = max(0, yi0), min(H_fig, yi1)
    if xi1 <= xi0 or yi1 <= yi0:
        return poly[:, 2].min(), poly[:, 2].max()
    crop = full_buf[yi0:yi1, xi0:xi1, :].copy()  # jen oblast téhle osy

    poly_px = _project_to_pixels(ax, poly)  # plné figure pixely, y nahoru
    # do souřadnic uvnitř ořezu (y dolů, jako pole obrázku)
    poly_crop = np.column_stack([poly_px[:, 0] - xi0, (H_fig - poly_px[:, 1]) - yi0])

    A = np.column_stack([poly_crop[:, 0], poly_crop[:, 1], np.ones(len(poly_crop))])
    coeffs, *_ = np.linalg.lstsq(A, poly[:, 2], rcond=None)  # z = a*px + b*py + c (přesné pro ortho projekci)

    gy, gx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    gx, gy = gx.ravel(), gy.ravel()
    inside = Path(poly_crop).contains_points(np.column_stack([gx, gy]))
    gx, gy = gx[inside], gy[inside]

    z_min, z_max = poly[:, 2].min(), poly[:, 2].max()
    z_vals = coeffs[0] * gx + coeffs[1] * gy + coeffs[2]
    t = (z_vals - z_min) / (z_max - z_min) if z_max > z_min else np.zeros_like(z_vals)
    src = np.asarray(cmap(np.clip(t, 0.0, 1.0)))[:, :3]

    dst = crop[gy, gx, :3].astype(float) / 255.0
    blended = plane_alpha * src + (1.0 - plane_alpha) * dst
    crop[gy, gx, 0:3] = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
    crop[gy, gx, 3] = 255

    for artist in far_artists:
        artist.remove()

    fig.dpi = original_dpi  # zpět na normální DPI pro zbytek kreslení (near hrany, hyperbola, ...)

    overlay = ax.inset_axes([0, 0, 1, 1], transform=ax.transAxes)
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)
    overlay.axis("off")
    overlay.patch.set_alpha(0.0)
    overlay.imshow(crop, extent=(0, 1, 0, 1), origin="upper", aspect="auto", interpolation="bilinear")
    overlay.set_zorder(ax.zorder - 1)  # pod obsah nakreslený do `ax` po tomhle bodu

    return z_min, z_max


def set_line(lines, index, **kwargs):
    """Nastaví vlastnosti linky s daným indexem (color, linewidth, alpha, linestyle, zorder, ...).

    `lines` je seznam vrácený z `plot_cube_cross_section` (třetí položka
    návratové n-tice). Vrací upravenou linku (Line3D), aby šlo volání i
    zřetězit.
    """
    line = lines[index]
    line.set(**kwargs)
    return line


def plot_cube_cross_section(elev, azim, z_rotation_deg, y_tilt_deg, ax=None,
                             show_plane=True, legend=True, show_line_numbers=True,
                             plane_color_by_z=False, plane_cmap="viridis",
                             plane_grid_resolution=40, plane_colorbar=False, plane_alpha=1.0,
                             plane_border=True, plane_border_color="black", plane_border_linewidth=1.2,
                             near_edge_color=None, far_edge_color=None,
                             near_style=None, far_style=None):
    """Vykreslí krychli [-1,1]^3 a její řez rovinou (viz `cube_cross_section`).

    `elev`/`azim` jsou stejné parametry jako u `Axes3D.view_init` - nastaví
    natočení 3D pohledu, a zároveň určí, co je z pohledu kamery "vepředu"
    (blíž kameře, plná čára navrch) a co "vzadu" (za rovinou z pohledu
    kamery, čárkovaně a průhledněji, vykreslené pod vším ostatním) - řešeno
    automaticky přes zorder, není potřeba to řešit ručně na volající straně.

    Pokud `legend` je True (default), přidá legendu popisující, která
    barva/styl čáry znamená co. Pokud `show_line_numbers` je True (default),
    ke každé nakreslené lince přidá do obrázku její index (uprostřed linky) -
    stejný index, pod kterým se linka objeví v vráceném seznamu `lines` a
    dá se použít v `set_line(lines, index, ...)`.

    Osy, ticky, mřížka i pozadí 3D boxu jsou vypnuté (čistý obrázek bez chrome).

    Pokud `plane_color_by_z` je True (default False), řezná rovina se místo
    jednolité barvy obarví barevným gradientem podle skutečné Z souřadnice
    (nejvyšší Z = jeden konec `plane_cmap`, nejnižší = druhý) - rovina se
    kvůli tomu vyplní jemnou trojúhelníkovou sítí (`plane_grid_resolution`
    bodů na stranu mřížky). `plane_colorbar=True` přidá k gradientu i
    barevnou škálu (colorbar).

    `plane_alpha` (default 1.0) nastaví průhlednost plochy:
      - při `plane_alpha == 1.0` se barva trojúhelníků sítě kreslí přímo,
        plně neprůhledně (žádné švy, protože žádné prolínání neprobíhá).
      - při `plane_alpha < 1.0` (a `plane_color_by_z=True`) se použije
        dvouprůchodové vykreslení: nejdřív se do `ax` nakreslí jen "far"
        vrstva (vzdálenější hrany krychle), zachytí se jako pixelový obrázek,
        do něj se v numpy jedním průchodem naalfa-blendne barevný gradient
        (bez švů - žádné mplot3d prolínání překrývajících se trojúhelníků),
        a živé far artisty nahradí tenhle statický obrázek jako pozadí. Vše
        nakreslené do `ax` POTÉ (near hrany, hyperbola, ...) se pak zobrazí
        normálně navrch - výsledek je SKUTEČNÁ průhlednost (far hrany
        prosvítají) bez viditelných švů.

    Pokud `plane_border` je True (default), obkreslí hranici řezného
    šestiúhelníku (spojnice sousedních průsečíků) výraznou barvou
    (`plane_border_color`, default černá) - jinak by okraj plochy nemusel
    být vidět tam, kde gradient vybledne skoro do bílé.

    `near_edge_color`/`far_edge_color` (default None -> "red"/"green") a
    `near_style`/`far_style` (default None -> vestavěné styly, dict s klíči
    jako `alpha`, `linestyle`, `zorder`) přebijí barvu/styl nerozříznutých
    hran krychle. DŮLEŽITÉ: tohle je jediný spolehlivý způsob, jak změnit
    barvu FAR hran, když používáš `plane_color_by_z=True` s `plane_alpha<1`
    (composite mód) - v tom režimu se far hrany po vykreslení "zapečou" do
    statického obrázku a přestanou být živé `Line3D` objekty, takže na ně
    `set_line(lines, index, ...)` po návratu z téhle funkce už nezabere.

    Vrací (intersections, segments, lines):
      - intersections, segments: viz `cube_cross_section`.
      - lines: seznam všech nakreslených Line3D objektů (hrany krychle i
        řezané front/back úsečky), v pořadí far hrany -> near hrany.
    """
    intersections, segments = cube_cross_section(z_rotation_deg, y_tilt_deg)

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")

    # Axes3D defaultně (computed_zorder=True) IGNORUJE ručně nastavené zorder
    # hodnoty a pořadí vykreslování si dopočítává sám podle 3D hloubky od
    # kamery - kvůli tomu se zorder schéma (far hrany/plocha/hyperbola/near
    # hrany) bez tohohle vůbec neprojevovalo. Tohle to vypne a nechá
    # rozhodovat explicitní zorder na jednotlivých artistech.
    ax.computed_zorder = False

    # Nastavení pohledu/limitů/stylu MUSÍ proběhnout před jakýmkoliv kreslením
    # a před případným zachycením pixelového bufferu (projekce `ax.get_proj()`
    # závisí na tomhle všem) - dřív se to dělalo až na konci, teď na začátku.
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")  # perspektiva by rovinné útvary opticky křivila
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
        axis.pane.fill = False
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.grid(False)
    # bílé pozadí drží jen `fig.patch` (nejzadnější vrstva) - `ax` samo o sobě
    # zůstává průhledné, protože jeho neprůhledné pozadí by jinak zakrylo
    # `fig.figimage` (kompozitovaná průhledná plocha, viz `_composite_gradient_plane`),
    # který sedí mezi figurou a osou.
    ax.set_facecolor("none")
    ax.figure.patch.set_alpha(1.0)
    ax.figure.patch.set_facecolor("white")

    # parametry přebijí vestavěné defaulty - viz docstring (hlavně kvůli
    # tomu, že far hrany v composite módu nejdou upravit post-hoc přes set_line)
    _near_style = near_style if near_style is not None else _NEAR_STYLE
    _far_style = far_style if far_style is not None else _FAR_STYLE
    _near_edge_color = near_edge_color if near_edge_color is not None else _NEAR_EDGE_COLOR
    _far_edge_color = far_edge_color if far_edge_color is not None else _FAR_EDGE_COLOR

    n = plane_normal(z_rotation_deg, y_tilt_deg)
    view_dir = camera_view_direction(elev, azim)
    # kladná normála roviny je blíž kameře, nebo dál - podle znaménka n . view_dir
    front_is_near = (n @ view_dir) >= 0
    cut_near_style, cut_far_style = (_near_style, _far_style) if front_is_near else (_far_style, _near_style)

    # hrany, které řez protíná, se nekreslí celé - jen jako front/back úsečky níž
    cut_edge_keys = {frozenset((cut.front.vertex, cut.back.vertex)) for cut in segments}

    # naplánuj všechny hrany (stejné pořadí jako dřív), ale ještě nekresli -
    # potřebujeme je rozdělit na far/near fázi kvůli kompozici mezi nimi
    tasks = []  # (p1, p2, color, style, is_near)
    for a, b in CUBE_EDGES:
        if frozenset((_round_point(a), _round_point(b))) in cut_edge_keys:
            continue
        midpoint_side_near = ((n @ ((a + b) / 2)) >= 0) == front_is_near
        style = _near_style if midpoint_side_near else _far_style
        color = _near_edge_color if midpoint_side_near else _far_edge_color
        tasks.append((a, b, color, style, midpoint_side_near))
    for cut in segments:
        tasks.append((cut.front.intersection, cut.front.vertex, "tab:blue", cut_near_style, True))
        tasks.append((cut.back.intersection, cut.back.vertex, "tab:orange", cut_far_style, False))

    lines = [None] * len(tasks)
    far_artists = []

    def _draw_task(i):
        p1, p2, color, style, _is_near = tasks[i]
        line, = ax.plot(*zip(p1, p2), color=color, linewidth=1.5, **style)
        lines[i] = line
        artists = [line]
        if show_line_numbers:
            mid = (np.asarray(p1) + np.asarray(p2)) / 2
            text = ax.text(*mid, str(i), color=color, fontsize=8, zorder=style.get("zorder", 0) + 1)
            artists.append(text)
        return artists

    for i, task in enumerate(tasks):
        if not task[4]:  # far fáze nejdřív
            far_artists.extend(_draw_task(i))

    pts = np.array(list(intersections)) if intersections else np.empty((0, 3))
    poly = None
    if show_plane and len(pts) >= 3:
        centroid = pts.mean(axis=0)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, ref)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        angles = np.arctan2((pts - centroid) @ v, (pts - centroid) @ u)
        poly = pts[np.argsort(angles)]

    use_composite = plane_color_by_z and poly is not None and plane_alpha < 1.0
    z_min = z_max = None

    if use_composite:
        cmap = plt.get_cmap(plane_cmap)
        z_min, z_max = _composite_gradient_plane(ax, poly, cmap, plane_alpha, far_artists)
        if plane_colorbar:
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=z_min, vmax=z_max))
            sm.set_array([])
            ax.figure.colorbar(sm, ax=ax, shrink=0.6, pad=0.05, label="z")
    elif poly is not None and plane_color_by_z:
        x, y, z, triangles = _filled_mesh_in_polygon(poly, u, v, centroid, plane_grid_resolution)
        cmap = plt.get_cmap(plane_cmap)
        z_min, z_max = z.min(), z.max()
        tri_z = z[triangles].mean(axis=1)
        t = (tri_z - z_min) / (z_max - z_min) if z_max > z_min else np.zeros_like(tri_z)
        rgba = cmap(t)
        white = np.array([1.0, 1.0, 1.0])
        blended = plane_alpha * rgba[:, :3] + (1.0 - plane_alpha) * white
        verts = np.stack([x[triangles], y[triangles], z[triangles]], axis=-1)
        surf = Poly3DCollection(verts, facecolors=blended, edgecolor="none",
                                 linewidth=0, antialiased=False)
        surf.set_zorder(2)  # mezi far hranami (1) a hyperbolou/body (3.x)
        ax.add_collection3d(surf)
        if plane_colorbar:
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=z_min, vmax=z_max))
            sm.set_array([])
            ax.figure.colorbar(sm, ax=ax, shrink=0.6, pad=0.05, label="z")
    elif poly is not None:
        plane = Poly3DCollection([poly], color="tab:green", alpha=0.25 if plane_alpha == 1.0 else plane_alpha)
        plane.set_zorder(2)  # mezi far hranami (1) a hyperbolou/body (3.x)
        ax.add_collection3d(plane)

    if poly is not None and plane_border:
        # hranice šestiúhelníku (spojnice sousedních průsečíků) - výrazný obrys
        # kolem řezné plochy, viditelný i tam, kde gradient vybledne skoro do bíla
        loop = np.vstack([poly, poly[:1]])
        ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color=plane_border_color,
                linewidth=plane_border_linewidth, zorder=2.5)

    for i, task in enumerate(tasks):
        if task[4]:  # near fáze - vždy navrch, i přes zkompozitovanou plochu
            _draw_task(i)

    if len(pts):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color="red", s=30, depthshade=False, zorder=4)

    if legend:
        handles = [
            Line2D([0], [0], color=_near_edge_color, label="hrana krychle (near)", **_near_style),
            Line2D([0], [0], color=_far_edge_color, label="hrana krychle (far)", **_far_style),
            Line2D([0], [0], color="tab:blue", label="řez hrany - front (near)", **_near_style),
            Line2D([0], [0], color="tab:orange", label="řez hrany - back (far)", **_far_style),
            Line2D([0], [0], color="red", marker="o", linestyle="", label="průsečík"),
        ]
        if show_plane and len(intersections) >= 3:
            if plane_color_by_z:
                handles.append(Patch(facecolor=plt.get_cmap(plane_cmap)(0.5), alpha=0.9,
                                      label="řezná rovina (gradient podle z)"))
            else:
                handles.append(Patch(facecolor="tab:green", alpha=0.25, label="řezná rovina"))
            if plane_border:
                handles.append(Line2D([0], [0], color=plane_border_color,
                                       linewidth=plane_border_linewidth, label="hranice šestiúhelníku"))
        ax.legend(handles=handles, loc="upper left", fontsize=8,
                  framealpha=1.0, facecolor="white", edgecolor="black")

    return intersections, segments, lines


if __name__ == "__main__":
    fig = plt.figure(figsize=(12, 4))

    params = [(20, -60, 0, 30), (20, -60, 25, 60), (20, -60, 45, 90)]
    for i, (elev, azim, z_rot, y_tilt) in enumerate(params, start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        plot_cube_cross_section(elev, azim, z_rot, y_tilt, ax=ax)
        ax.set_title(f"z_rot={z_rot}°, y_tilt={y_tilt}°")

    fig.tight_layout()
    fig.savefig("cube_section_test.png", dpi=110)
    print("ok")
