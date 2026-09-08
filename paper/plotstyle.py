import copy

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator


def style_ticks(ax, axis="xy", which="major", ticklength=None, **kwargs):
    """
    Nastaví na dane ose 'obalkove' tiky:
      - primarni strana (bottom / left) ma tiky dovnitr i ven ('inout')
      - protejsi strana (top / right) ma tiky jen dovnitr ('in'), bez popisku

    Parametry
    ----------
    ax : matplotlib.axes.Axes
        Osa, na kterou se styl aplikuje.
    axis : str
        Ktere osy stylovat - "x", "y", "xy" nebo "x y" (obe).
    which : str
        "major", "minor" nebo "both" - na ktere tiky se styl aplikuje.
        Pokud pouzijes "minor"/"both" a minor tiky jeste nejsou zapnute,
        funkce je automaticky zapne pomoci AutoMinorLocator - ale jen na
        linearni ose. Na log-ose se AutoMinorLocator nepouziva (na velkem
        rozsahu by generoval tisice tiku a spadl by na MAXTICKS), takze se
        tam ponecha vychozi (log) minor locator.
    ticklength : float, optional
        Delka tiku (odpovida 'length' v ax.tick_params). Pokud None (default),
        nic se nemeni - pouzije se soucasna/vychozi delka.
        Pozor: matplotlib u direction='inout' kresli symetricky marker '|',
        kde 'size' je soucet obou smeru - ven tedy trci jen polovina. Aby
        primarni (bottom/left, inout) strana trcela ven vizualne stejne
        dlouho jako ticklength, nastavi se ji delka 2*ticklength; protejsi
        (top/right, jen 'in') strana dostane ticklength primo, protoze jde
        jen jednim smerem.
    **kwargs
        Dalsi kwargs predane primo do ax.tick_params() (napr. width, color,
        labelsize, ...) - aplikuji se stejne na obe strany (primarni i
        protejsi twin osu).

    Vraci
    -----
    list[matplotlib.axes.Axes]
        Seznam pomocnych (twin) os, ktere funkce vytvorila - drz si na ne
        referenci, pokud je chces jeste dal upravovat.
    """
    axes_to_do = set(axis.replace(" ", "").lower())
    if not axes_to_do <= {"x", "y"}:
        raise ValueError(f"Neplatna hodnota axis={axis!r}, pouzij 'x', 'y', 'xy' nebo 'x y'.")

    created = []

    primary_kwargs = dict(kwargs)
    secondary_kwargs = dict(kwargs)
    if ticklength is not None:
        primary_kwargs["length"] = 2 * ticklength  # inout -> ven trci jen polovina
        secondary_kwargs["length"] = ticklength    # in -> jde jen dovnitr, cela delka

    if which in ("minor", "both"):
        if "x" in axes_to_do and ax.get_xscale() == "linear":
            ax.xaxis.set_minor_locator(AutoMinorLocator())
        if "y" in axes_to_do and ax.get_yscale() == "linear":
            ax.yaxis.set_minor_locator(AutoMinorLocator())

    if "x" in axes_to_do:
        ax.tick_params(axis="x", which=which, bottom=True, top=False,
                        direction="inout", **primary_kwargs)

        ax_top = ax.twiny()
        ax_top.set_xscale(ax.get_xscale())
        ax_top.set_xlim(ax.get_xlim())
        # twiny() vytvori novou osu s vlastnimi (defaultnimi) spiny, ktere by
        # se vykreslily pres uz existujici (treba obarvene) spiny puvodni
        # osy - tiky nezavisi na viditelnosti spinu, takze je klidne schovame.
        for spine in ax_top.spines.values():
            spine.set_visible(False)
        ax_top.xaxis.set_major_locator(copy.copy(ax.xaxis.get_major_locator()))
        ax_top.xaxis.set_minor_locator(copy.copy(ax.xaxis.get_minor_locator()))
        # nejdriv vse vypnout, pak zapnout jen pozadovane "which"
        ax_top.tick_params(axis="x", which="both", top=False, bottom=False,
                            labeltop=False, labelbottom=False)
        ax_top.tick_params(axis="x", which=which, top=True, direction="in",
                            **secondary_kwargs)
        created.append(ax_top)

    if "y" in axes_to_do:
        ax.tick_params(axis="y", which=which, left=True, right=False,
                        direction="inout", **primary_kwargs)

        ax_right = ax.twinx()
        ax_right.set_yscale(ax.get_yscale())
        ax_right.set_ylim(ax.get_ylim())
        # stejny duvod jako u twiny() vyse - schovat defaultni spiny
        for spine in ax_right.spines.values():
            spine.set_visible(False)
        ax_right.yaxis.set_major_locator(copy.copy(ax.yaxis.get_major_locator()))
        ax_right.yaxis.set_minor_locator(copy.copy(ax.yaxis.get_minor_locator()))
        # nejdriv vse vypnout, pak zapnout jen pozadovane "which"
        ax_right.tick_params(axis="y", which="both", left=False, right=False,
                              labelleft=False, labelright=False)
        ax_right.tick_params(axis="y", which=which, right=True, direction="in",
                              **secondary_kwargs)
        created.append(ax_right)

    return created


if __name__ == "__main__":
    import numpy as np

    x = np.linspace(0, 10, 200)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(x, np.sin(x))
    style_ticks(axes[0], axis="x", which="major")
    axes[0].set_title('axis="x", which="major"')

    axes[1].plot(x, np.sin(x))
    style_ticks(axes[1], axis="xy", which="both")
    axes[1].set_title('axis="xy", which="both"')

    axes[2].plot(x, np.sin(x))
    style_ticks(axes[2], axis="x y", which="minor")
    axes[2].set_title('axis="x y", which="minor"')

    fig.tight_layout()
    fig.savefig("tick_style_test.png", dpi=110)
    print("ok")