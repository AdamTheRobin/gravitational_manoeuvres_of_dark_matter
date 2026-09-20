# ——— samostatná buňka: vlastní importy, styl i načtení databáze (nezávisí na jiných buňkách) ———
import glob
import os
import pickle
import plot_options   # ukládání a zobrazení grafů: viz plot_options.py
import numpy as np
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.ticker import LogLocator, LogFormatterSciNotation, FixedLocator, FuncFormatter, AutoMinorLocator

mpl.rcdefaults()   # čistý start, žádná závislost na tom, co běželo před touto buňkou
for _f in glob.glob(os.path.expanduser("~/Library/Fonts/cmun*.ttf")):
    fm.fontManager.addfont(_f)
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm",
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "figure.titlesize": 16,
})

# result_database.pkl vzniká v galactic_scale/evaluation_run.py
DATABASE_PATH = next(path for path in ("../result_database.pkl", "result_database.pkl",
                                       "galactic_scale/result_database.pkl") if os.path.exists(path))
with open(DATABASE_PATH, "rb") as database_file:
    database = pickle.load(database_file)

mpl.rcParams["font.size"] = 16   # velikost textu tohoto grafu

import numpy as np
import matplotlib.ticker as ticker
from matplotlib.ticker import LogLocator  # ← nový import
import matplotlib as mpl
from matplotlib.ticker import ScalarFormatter
from scipy.signal import convolve2d
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

class DotScalarFormatter(ScalarFormatter):
    def get_offset(self):
        """
        Override the offset string to use \cdot instead of \times.
        """
        if self.orderOfMagnitude != 0:
            return r"$\cdot 10^{{{}}}$".format(self.orderOfMagnitude)
        else:
            return ""

class DotScalarFormatterH(ScalarFormatter):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('useMathText', True)
        kwargs.setdefault('useOffset', True)
        super().__init__(*args, **kwargs)

    def get_offset(self):
        if self.orderOfMagnitude != 0:
            return r"$\cdot 10^{{{}}}$".format(self.orderOfMagnitude)
        return ""

    def format_data_short(self, value):
        # Suppress scientific notation in tick labels
        return f"{value:.3g}"

matrix = database["pertubation"]["reduced"]   # change operator on the short (< v_max) bins
Z = np.abs(matrix)


class DotScalarFormatterH(ScalarFormatter):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('useMathText', True)
        kwargs.setdefault('useOffset', True)
        super().__init__(*args, **kwargs)

    def get_offset(self):
        if self.orderOfMagnitude != 0:
            return r"$\cdot 10^{{{}}}$".format(self.orderOfMagnitude)
        return ""

    def format_data_short(self, value):
        # Suppress scientific notation in tick labels
        return f"{value:.3g}"


mpl.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{upgreek}\usepackage{siunitx}\usepackage{amsmath}\usepackage{amsfonts} \usepackage{amssymb}"
})

# --- Smoothing function (unchanged) ---
def round_smooth(data, upscale=5, blur=2):
    upscaled = np.kron(data, np.ones((upscale, upscale)))
    size = 2 * blur + 1
    weights = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            dist = abs(i - blur) + abs(j - blur)
            weights[i, j] = 1 / (2 ** dist) if dist > 0 else 1
    weights /= weights.sum()
    return convolve2d(upscaled, weights, mode='same', boundary='symm')


def smooth_contour_grid(data, upscale=5, floor=1e-14, k=2):
    """k=2 -> kvadratický spline, k=3 -> kubický."""
    logd = np.log10(np.maximum(data, floor))
    x = np.arange(data.shape[0])
    y = np.arange(data.shape[1])
    spline = RectBivariateSpline(x, y, logd, kx=k, ky=k)
    xf = np.linspace(0, data.shape[0]-1, data.shape[0]*upscale)
    yf = np.linspace(0, data.shape[1]-1, data.shape[1]*upscale)
    fine_log = spline(xf, yf)
    return fine_log  # contour na tomhle, levels v log10, nebo 10**fine_log zpět

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RectBivariateSpline


def round_smooth_2(data, upscale=5, sigma=5, degree=5, floor=1e-14, log=True):
    """
    1) log10 prostor (kvůli velkému dynamickému rozsahu dat)
    2) reálný izotropní Gaussův blur (odstraní šum mezi sousedy)
    3) spline jen pro navýšení rozlišení (žádné nové vlnění)

    sigma  : síla vyhlazení - zvyšuj, dokud kontury nepřestanou vlnit
    degree : 2 = kvadratický spline, 3 = kubický
    log    : True -> pracuje v log10 (doporučeno přes víc řádů)

    Vrací matici na jemnější mřížce, ve stejném prostoru jako `log`
    (pokud log=True, levels pro contour zadávej jako np.log10(level),
    nebo si výsledek zpětně exponenciuj: 10**fine).
    """
    d = np.log10(np.maximum(data, floor)) if log else data.astype(float)
    d_smooth = gaussian_filter(d, sigma=sigma)

    x = np.arange(d.shape[0])
    y = np.arange(d.shape[1])
    spline = RectBivariateSpline(x, y, d_smooth, kx=degree, ky=degree)

    xf = np.linspace(0, d.shape[0] - 1, d.shape[0] * upscale)
    yf = np.linspace(0, d.shape[1] - 1, d.shape[1] * upscale)
    return spline(xf, yf)

from scipy.interpolate import splprep, splev

def smooth_level_curve(grid, level, smoothing=0, n_points=400):
    """Vytáhne konturu pro JEDNU hladinu `level` z 2D pole `grid`
       (indexy pixelů, ne datové souřadnice) a vrátí seznam hladkých
       (xs, ys) - kubický spline, C2 spojitá (nikde nulová křivost).

       Poznámka: marching squares (ax.contour) vrací vždy lomenou čáru
       bez ohledu na to, jak hladké je `grid` - proto se extrahované
       body ještě jednou proloží splinem.
    """
    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(grid, levels=[level])
    plt.close(fig_tmp)

    paths = []
    for seg in cs.allsegs[0]:
        x, y = seg[:, 0], seg[:, 1]
        keep = np.concatenate(([True], (np.diff(x)**2 + np.diff(y)**2) > 1e-12))
        x, y = x[keep], y[keep]
        if len(x) < 4:
            paths.append((x, y))
            continue
        tck, u = splprep([x, y], s=smoothing, k=3)
        xs, ys = splev(np.linspace(0, 1, n_points), tck)
        paths.append((xs, ys))
    return paths


def add_labeled_smooth_line(ax, xs, ys, text, fontsize=10, color='white', gap_pad=1.4, lw=1, label_frac=0.5):
    """Nakreslí (xs, ys) a do zvoleného místa (`label_frac`, podíl DÉLKY
       čáry, ne počtu bodů - 0.5 = uprostřed, 0.33 = ve třetině) vloží
       `text` zarovnaný podél tečny křivky, s mezerou v čáře pod popiskem
       - ruční obdoba ax.clabel(inline=True) pro čáry, které nejsou
       pravou ContourSet (ax.clabel gap-cutting umí pracovat jen s
       vlastní ContourSet, ne s libovolně nakreslenou Line2D)."""

    disp = ax.transData.transform(np.column_stack([xs, ys]))
    d = np.hypot(np.diff(disp[:, 0]), np.diff(disp[:, 1]))
    cum = np.concatenate([[0], np.cumsum(d)])
    mid = int(np.searchsorted(cum, cum[-1] * label_frac))
    mid = max(2, min(mid, len(xs) - 3))

    i0, i1 = max(mid - 2, 0), min(mid + 2, len(xs) - 1)
    dx, dy = disp[i1] - disp[i0]
    angle = np.degrees(np.arctan2(dy, dx))
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180

    label = ax.text(xs[mid], ys[mid], text, ha='center', va='center',
                     rotation=angle, rotation_mode='anchor',
                     fontsize=fontsize, color=color, zorder=5)

    ax.figure.canvas.draw()
    bbox = label.get_window_extent(renderer=ax.figure.canvas.get_renderer())
    half_w = bbox.width / 2 * gap_pad

    mid_cum = cum[mid]
    before = cum < mid_cum - half_w
    after = cum > mid_cum + half_w

    ax.plot(xs[before], ys[before], color=color, lw=lw, solid_capstyle='round')
    ax.plot(xs[after], ys[after], color=color, lw=lw, solid_capstyle='round')


def pixel_boundary_segments(mask):
    """Přesná pixelová hranice masky (2D bool pole) - žádná interpolace,
       hrana je vždy přesně na hraně buňky bez ohledu na hodnotu levelu
       (na rozdíl od marching-squares na upscalovaném/rozkopírovaném poli,
       kde poloha hrany plave podle toho, kam mezi dvě sousední hodnoty
       level padne). Bere v úvahu jen VNITŘNÍ hrany - okraj matice se
       neuzavírá, aby oblast dotýkající se kraje zůstala otevřená
       polylinka a ne umělá smyčka přes rám grafu."""
    nrows, ncols = mask.shape
    segments = []
    for i in range(1, nrows):
        diff = mask[i - 1, :] != mask[i, :]
        for j in np.where(diff)[0]:
            segments.append(((j, i), (j + 1, i)))
    for j in range(1, ncols):
        diff = mask[:, j - 1] != mask[:, j]
        for i in np.where(diff)[0]:
            segments.append(((j, i), (j, i + 1)))
    return segments


def assemble_paths(segments):
    """Poskládá jednotlivé úsečky z pixel_boundary_segments do
       souvislých seřazených polylinek (procházením grafu hrana-po-hraně),
       aby se na ně dal navázat spline/Gaussovo vyhlazení - jednotlivé
       úsečky samy o sobě pořadí nemají."""
    from collections import defaultdict
    adj = defaultdict(list)
    for a, b in segments:
        adj[a].append(b)
        adj[b].append(a)

    def eid(a, b):
        return (a, b) if a <= b else (b, a)

    used = set()

    def walk(start):
        path = [start]
        current = start
        while True:
            nbrs = [n for n in adj[current] if eid(current, n) not in used]
            if not nbrs:
                break
            nxt = nbrs[0]
            used.add(eid(current, nxt))
            path.append(nxt)
            current = nxt
        return path

    paths = []
    # nejdřív otevřené konce (hranice dotýkající se okraje matice)
    for v in list(adj.keys()):
        if len(adj[v]) == 1 and any(eid(v, n) not in used for n in adj[v]):
            paths.append(walk(v))
    # pak zbylé uzavřené smyčky (hranice zcela uvnitř matice)
    for v in list(adj.keys()):
        while any(eid(v, n) not in used for n in adj[v]):
            paths.append(walk(v))
    return paths


from scipy.ndimage import gaussian_filter1d

def gaussian_path_smooth(points, sigma=3, closed=False):
    """Gaussovsky vyhladí souřadnice PODÉL přesné pixelové hranice
       (na rozdíl od round_smooth_2, kde se Gaussem rozmazávalo pole
       PŘED prahováním - to mohlo hranici systematicky posunout).
       Tady se vyhlazuje x(t), y(t) samotné hraniční čáry, takže
       výsledek zůstává těsně "nalepený" na skutečnou hranici a
       odchylka je přímo řízená parametrem `sigma` (v jednotkách
       buněk podél čáry), ne náhodně závislá na síle blur pole."""
    pts = np.array(points, dtype=float)
    mode = 'wrap' if closed else 'nearest'
    sx = gaussian_filter1d(pts[:, 0], sigma=sigma, mode=mode)
    sy = gaussian_filter1d(pts[:, 1], sigma=sigma, mode=mode)
    if not closed:
        # 'nearest' padding tahá krajní body dovnitř (jsou to jednostranné
        # vážené průměry) - ukotvi je zpátky na skutečný okraj matice,
        # jinak křivka nedosáhne až k rámu grafu (nejde "od kraje ke kraji").
        sx[0], sy[0] = pts[0]
        sx[-1], sy[-1] = pts[-1]
    return np.column_stack([sx, sy])


def centered_text(ax, x, y, s, color='black', bg_color=None, fontsize=10, **kwargs):
    """`va='center'`/`ha='center'` centrují text podle FONTOVÉHO
       layout-boxu (počítá i s místem pro dolní tahy typu y/g a s
       "advance width" znaku), ne podle skutečně vykresleného
       ("inkoustového") rozsahu - proto úzké znaky jako "1" nebo číslice
       bez dolního tahu opticky plavou mimo zamýšlenou pozici.

       S `text.usetex=True` navíc `get_window_extent()` vrací bbox
       spočtený z TeX/dvipng metrik (.tfm), který se od skutečně
       vykreslených pixelů může lišit o pár pixelů - ořez podle bboxu
       pak může kus glyfu prostě uříznout, takže dopočtený "inkoustový"
       střed je systematicky posunutý (přesně artefakt, který byl vidět
       na "1", "4", "7"). Proto se tady bbox vůbec nepoužívá jako zdroj
       ořezu - hledá se ve velkorysém pevném okně kolem cílového bodu
       (x, y) a pixely se klasifikují podle toho, jestli jsou blíž barvě
       textu, nebo blíž SKUTEČNÉ (známé) barvě pozadí `bg_color` - to je
       robustní jak vůči barevnému gradientu colormapy, tak vůči
       nepřesným TeX metrikám.

       (Poznámka: pro colorbar níže se teď místo této auto-detekce
       používá ruční `manual_offsets` - je to spolehlivější napříč
       různými LaTeX instalacemi. Funkce zůstává definovaná pro
       případ, že by se auto-detekce ještě hodila.)"""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    txt = ax.text(x, y, s, va='center', ha='center', color=color, fontsize=fontsize, **kwargs)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    buf = np.asarray(renderer.buffer_rgba())
    fh, fw = buf.shape[0], buf.shape[1]

    target_disp = ax.transData.transform((x, y))
    half = fig.dpi / 72 * fontsize * 1.5
    cx, cy = target_disp
    px0 = max(int(cx - half), 0)
    px1 = min(int(cx + half), fw)
    py0 = max(fh - int(cy + half), 0)
    py1 = min(fh - int(cy - half), fh)
    crop = buf[py0:py1, px0:px1, :3].astype(float)

    fg_rgb = np.array(mcolors.to_rgb(color)) * 255
    if bg_color is not None:
        bg_rgb = np.array(mcolors.to_rgb(bg_color)) * 255
        dist_fg = np.linalg.norm(crop - fg_rgb, axis=2)
        dist_bg = np.linalg.norm(crop - bg_rgb, axis=2)
        match = dist_fg < dist_bg
    else:
        diff = np.abs(crop - fg_rgb).sum(axis=2)
        match = diff < 80
    rows = np.where(match.any(axis=1))[0]
    cols = np.where(match.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return txt

    ink_top_disp = fh - (py0 + rows.min())
    ink_bot_disp = fh - (py0 + rows.max() + 1)
    ink_center_disp_y = (ink_top_disp + ink_bot_disp) / 2

    ink_left_disp = px0 + cols.min()
    ink_right_disp = px0 + cols.max() + 1
    ink_center_disp_x = (ink_left_disp + ink_right_disp) / 2

    dx = target_disp[0] - ink_center_disp_x
    dy = target_disp[1] - ink_center_disp_y
    new_data = ax.transData.inverted().transform(
        (target_disp[0] + dx, target_disp[1] + dy))
    txt.set_position((new_data[0], new_data[1]))
    return txt

# --- Data setup (assumed defined elsewhere) ---
# transformationMatrices: dict of 2D arrays
# marginalDistributions: dict with ["in"], ["out"] arrays
# v_vals: 1D array of bin edges
# v_centers: 1D array of bin centers

key = "G"
smoothed = round_smooth_2(matrix)

#  upscale=4, blur=4)


# ——— Manual axes placement ———
# Výška obrázku je přizpůsobená obsahu (graf zůstává čtvercový 3.42 x 3.42 palce jako dřív),
# takže nahoře nezůstává prázdné místo. Zvětši `fig_height`, pokud by nahoře chybělo místo pro popisky.
fig_width, fig_height = 6, 4.6
main_size   = 0.57                                   # šířka hlavního grafu (podíl šířky obrázku)
main_height = main_size * fig_width / fig_height     # stejná fyzická výška -> čtverec
idx_axis_gap = 0.06  # místo pro osu indexu i (popisky i, label i) mezi grafem a colorbarem; menší = colorbar blíž k popisku i (dřív 0.08)
margin_left  = 0.11  # místo pro popisky rychlosti vlevo (dřív nebylo potřeba,
margin_bottom = 0.10 * 6 / fig_height  # protože x osa byla nahoře díky matshow default chování)
top_height  = 0.3
right_width = 0.3
cbar_width  = 0.1
diff_height = 0.05
pad         = 0.02
fs          = 10
plt.rcParams.update({'font.size': 16})

fig = plt.figure(figsize=(fig_width, fig_height))
ax_main      = fig.add_axes([margin_left, margin_bottom, main_size, main_height])
ax_cbar      = fig.add_axes([margin_left + main_size + idx_axis_gap + pad, margin_bottom, cbar_width - pad, main_height])
left_diff    = main_size + pad
bottom_diff  = main_size + (top_height - diff_height)
width_diff   = 1 - left_diff + cbar_width

#ax_main.clabel(contour, inline=True, fontsize=8, fmt='%1.1f', colors='white')
# --- Colormap & normalization ---

#norm = mcolors.CenteredNorm()
#cmap = cm.get_cmap('Spectral')

# ——— Sample data ———

# ——— Enable ticks ———
for ax in (ax_main,ax_cbar):
    ax.minorticks_on()
    ax.xaxis.set_major_locator(ticker.AutoLocator())
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_major_locator(ticker.AutoLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

# ——— Plot ———
ax_main.set_xlabel(r'$v_{\mathrm{in}}\ [\mathrm{km\cdot s^{-1}}]$')
ax_main.set_ylabel(r'$v_{\mathrm{out}}\ [\mathrm{km\cdot s^{-1}}]$')

extent = [0, 540, 540, 0]
# Rozsah barevné škály: hodnoty nad cbar_max se vybarví barvou maxima (colorbar končí na cbar_max, nahoře se šipkou),
# hodnoty pod cbar_min barvou minima. None = automaticky podle dat.
cbar_min, cbar_max = 1e-14, None
abs_matrix = np.abs(matrix)
positive = abs_matrix[abs_matrix > 0]
cbar_extend = ("min" if cbar_min is not None and cbar_min > positive.min() else "neither") if cbar_max is None or cbar_max >= positive.max() else               ("both" if cbar_min is not None and cbar_min > positive.min() else "max")
image = ax_main.matshow(abs_matrix, aspect='auto', cmap="viridis", extent=extent,
                        norm=LogNorm(vmin=cbar_min, vmax=cbar_max), interpolation="none")
image.set_rasterized(True)

# matshow defaultně dává popisky osy x nahoru - chceme rychlosti (v_in/v_out)
# dole a vlevo (standardní chování), a nahoře/vpravo místo toho indexy
# matice i, j (řádek/sloupec, 1-based) - spřažené s hlavní osou přes
# funkce převodu rychlost<->index, takže se drží stejného rozsahu i po
# set_xlim/set_ylim níže.
ax_main.xaxis.set_ticks_position('bottom')
ax_main.xaxis.set_label_position('bottom')

N_idx = matrix.shape[0]
cellw_idx = (extent[1] - extent[0]) / N_idx
cellh_idx = (extent[3] - extent[2]) / N_idx

def v_to_idx_x(v):
    return v / cellw_idx + 0.5

def idx_to_v_x(idx):
    return (idx - 0.5) * cellw_idx

def v_to_idx_y(v):
    return v / cellh_idx + 0.5

def idx_to_v_y(idx):
    return (idx - 0.5) * cellh_idx

ax_top = ax_main.secondary_xaxis('top', functions=(v_to_idx_x, idx_to_v_x))
j_label_pad = 8   # vzdálenost popisku j od horní osy v bodech (výchozí matplotlib = 4; větší = výš)
ax_top.set_xlabel('$j$', labelpad=j_label_pad)
ax_top.xaxis.set_major_locator(ticker.MultipleLocator(1))



ax_right = ax_main.secondary_yaxis('right', functions=(v_to_idx_x, idx_to_v_x))
ax_right.set_ylabel('$i$')
ax_right.yaxis.set_major_locator(ticker.MultipleLocator(1))

cbar = fig.colorbar(image, cax=ax_cbar, orientation='vertical', extend=cbar_extend)
cbar.set_label(r"$(| \mathbb{G} |)_{ij}\ [-]$")
cbar.ax.minorticks_on()



# ——— Add major & minor ticks styling ———
all_axes = [ax_main, cbar.ax, ax_top, ax_right]
for ax in all_axes:
    ax.tick_params(which='major', direction='inout', length=3, width=0.5)

# Index osy (i, j) mají tick po každé jednotce (1-27) - při výchozí
# velikosti textu (font.size=16 z rcParams) by se 27 popisků vedle sebe
# nevešlo, proto menší text jen pro ně.
ax_top.tick_params(labelsize=7)
ax_right.tick_params(labelsize=7)
plt.setp(ax_top.get_xticklabels(), rotation=90)

# Colorbar má 8 hlavních dekád (10^-7 až 10^-14) - při výchozí velikosti
# textu matplotlib každou druhou kvůli překryvu automaticky schovává,
# menší popisky je všechny udrží viditelné.
cbar.ax.tick_params(labelsize=11)

# ——— Hide major tick labels on marginal histograms ———


# ——— Add grid lines ———
#ax_main.grid(True, which='major', linestyle=(0, (8, 10)), color="white", alpha=0.25, lw=0.5)
for line in ax_main.get_xgridlines() + ax_main.get_ygridlines():
    line.set_dash_capstyle('round')


# ——— Adjust minor ticks on colorbars to 'in' only ———
cbar.ax.tick_params(which='minor', direction='in', length=3, width=1)

print(np.mean(np.abs(matrix)))

# ——— Contour levels (ručně) ———
actual_levels = [1.5e-14, 2e-13, 2e-12, 2e-11, 6e-11, 3e-10, 5e-9]
print("contour levels:", [f"{level:.2e}" for level in actual_levels])
label_dict = {lvl: f"${i + 1}$" for i, lvl in enumerate(actual_levels)}

# ——— Vzhled čar ———
# label_gap_pad: jak daleko od čísla (popisku) čára končí. Mezera je poloviční šířka popisku * label_gap_pad:
#                1.0 = čára se dotýká okraje čísla, menší = čáry těsněji nalepené na číslo (0 = čára prochází pod číslem),
#                větší = větší mezera. Lze i po hladinách: label_gap_pad_per_level = {7: 1.0}.
# line_sigma:    vyhlazení čáry podél hranice (v buňkách): 0 = přesně po hraně čtverců, větší = hladší/volnější.
# hidden_lines:  větve čar, které se nekreslí, jako (číslo hladiny, "below" / "above") -
#                "below" = větev pod diagonálou (v_out > v_in), "above" = nad ní.
label_gap_pad = 1.4
label_gap_pad_per_level = {}
line_sigma = 3
line_sigma_per_level = {}
hidden_lines = [(1, "below")]

xmin, xmax, ymin, ymax = extent
ax_main.set_xlim(xmin, xmax)
ax_main.set_ylim(ymin, ymax)
fig.canvas.draw()

# Hladká kontura vzniká PŘÍMO z přesné pixelové hranice
# (pixel_boundary_segments) Gaussovým vyhlazením souřadnic podél čáry
# (gaussian_path_smooth) - je to tedy jen vyhlazená verze téže hranice,
# takže se od té "hranaté" nemůže odlepit o víc, než dovolí `sigma`
# (na rozdíl od dřívější varianty, kde se hladká kontura počítala
# samostatně z Gaussem rozmazaného POLE a mohla od skutečné hranice
# ujet nekontrolovaně).
from matplotlib.collections import LineCollection

N = matrix.shape[0]
cellw = (xmax - xmin) / N
cellh = (ymax - ymin) / N

# Matice je "nedefinovaná" v buňkách, kde je 0 nebo NaN (např. diagonála
# vynulovaná/na NaN v dřívějších buňkách) - tam se hladká (vyhlazená)
# čára nesmí kreslit, i když by tam Gaussovo vyhlazení jinak zabloudilo.
valid = np.isfinite(matrix) & (matrix != 0)

for level in actual_levels:
    mask = np.abs(matrix) >= level
    segs = pixel_boundary_segments(mask)

    if False:
        #Ostrá/pixelová varianta pro srovnání (zapni odkomentováním):
        lines = [
            [(xmin + x0 * cellw, ymin + y0 * cellh), (xmin + x1 * cellw, ymin + y1 * cellh)]
            for (x0, y0), (x1, y1) in segs
        ]
        lc = LineCollection(lines, colors='red', linewidths=1, zorder=1)
        ax_main.add_collection(lc)

    if True:
        for path in assemble_paths(segs):
            closed = path[0] == path[-1]
            level_number = actual_levels.index(level) + 1
            pts = gaussian_path_smooth(path, sigma=line_sigma_per_level.get(level_number, line_sigma), closed=closed)
            data_x = xmin + pts[:, 0] * cellw
            data_y = ymin + pts[:, 1] * cellh
            if len(data_x) < 8:
                continue

            # větev pod diagonálou = řádky (v_out) mají v průměru větší index než sloupce (v_in)
            side = "below" if np.mean(pts[:, 1] - pts[:, 0]) > 0 else "above"
            if (level_number, side) in hidden_lines:
                continue

            # Nekresli tu část vyhlazené čáry, která zabíhá do buňky, kde
            # je matice nedefinovaná (0/NaN) - jen tenhle úsek se vynechá,
            # zbytek čáry (a případný popisek) zůstává.
            col = np.clip(np.floor(pts[:, 0]).astype(int), 0, N - 1)
            row = np.clip(np.floor(pts[:, 1]).astype(int), 0, N - 1)
            ok = valid[row, col]

            i, n = 0, len(pts)
            while i < n:
                if not ok[i]:
                    i += 1
                    continue
                j = i
                while j < n and ok[j]:
                    j += 1
                seg_x, seg_y = data_x[i:j], data_y[i:j]
                if len(seg_x) >= 8:
                    # "7" má popisek posunutý na 33 % délky čáry (místo
                    # výchozích 50 % uprostřed) - na požádání.
                    label_frac = 0.45 if label_dict[level] == "$7$" else 0.5
                    add_labeled_smooth_line(ax_main, seg_x, 540.-seg_y, label_dict[level], fontsize=fs, lw=0.75, label_frac=label_frac,
                                            gap_pad=label_gap_pad_per_level.get(level_number, label_gap_pad))
                    # jen PRVNÍ dost dlouhý platný úsek téže cesty se
                    # kreslí (a dostane popisek) - jakékoli další útržky
                    # (krátké i dlouhé) jsou jen odpojené "ocásky" bez
                    # návaznosti na popisek, proto se zahazují
                    break
                i = j

# Ruční doladění polohy jednotlivých čísel (1-7) v colorbaru - (dx, dy)
# v "offset points" (1/72 palce, nezávislé na dpi i na tom, jak přesně
# LaTeX vykreslí daný glyf). Automatická ("inkoustová") detekce středu
# je citlivá na verzi LaTeX fontů na konkrétním stroji, takže tady je
# jednodušší a spolehlivější číslo podle oka doladit ručně - uprav
# hodnoty, znovu spusť buňku, zkontroluj, opakuj.
manual_offsets = {
    1: (0, 0),
    2: (0, 0),
    3: (0, 0),
    4: (0, 0),
    5: (0, 0),
    6: (0, 0),
    7: (0, 0),
}

label_gap_frac = 0.2  # fraction of height
for i, level in enumerate(actual_levels):
    xmin, xmax = cbar.ax.get_xlim()
    xmid = 0.5 * (xmin + xmax)
    gap = (xmax - xmin) * label_gap_frac / 2

    # Draw hlines excluding label area
    cbar.ax.hlines(level, xmin, xmid - gap, color='white', linewidth=0.6)
    cbar.ax.hlines(level, xmid + gap, xmax, color='white', linewidth=0.6)

    dx_pts, dy_pts = manual_offsets.get(i + 1, (0, 0))
    # Zabaleno v $...$ (math mode) - stejná cesta jako matplotlib
    # používá pro tick labely ($\mathdefault{10^{-7}}$), takže naše
    # číslice sedí PŘESNĚ na stejný font/velikost bez ohledu na to,
    # jaký fontový balíček je (ne)nainstalovaný v preambuli.
    cbar.ax.annotate(f"${i + 1}$", xy=(xmid, level), xycoords='data',
                      xytext=(dx_pts, dy_pts), textcoords='offset points',
                      ha='center', va='center', color='white', fontsize=fs)

# LogNorm barvy vyžadují logaritmický formatter/locator - ne lineární
# ScalarFormatter s powerlimits (ten na log ose dělal nesmyslné
# "sdílené" popisky se společným exponentem místo skutečných 10^-n).
cbar.ax.yaxis.set_major_locator(LogLocator(base=10))
cbar.ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation(base=10))
cbar.ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
cbar.ax.yaxis.set_minor_formatter(ticker.NullFormatter())
cbar.update_ticks()

cbar.ax.tick_params(which='minor', direction='in', length=3, width=0.5)


x = np.arange(27)*20+10
ax_main.scatter(x,x, facecolors="none", edgecolors = "black", marker="s", s=10, lw=0.5)


x = np.arange(27)
plot_options.save_figure("contour_plot_really")

plot_options.show()