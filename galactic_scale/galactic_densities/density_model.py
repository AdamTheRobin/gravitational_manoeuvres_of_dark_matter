#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Milky Way stellar-dark matter interaction term.
Sormani et al. (2022) analytic stellar density model + NFW halo (Navarro et al. 1996; parameters of Cirelli et al. 2024).
"""

import numpy as np
from function_caching.caching import cache_function
from evaluation_mode import CACHE

def rho_sormani(x, y, z):
    """Analytic stellar *mass* density [Msun/kpc^3]."""
    p = {
        'rho1': 0.316e10, 'x1': 0.490, 'y1': 0.392, 'z1': 0.229,
        'c_par': 1.991, 'c_perp': 2.232, 'm': 0.873, 'alpha': 0.626,
        'n': 1.940, 'c': 1.342, 'xc': 0.751, 'yc': 0.469, 'rcut': 4.370,
        'rho2': 0.050e10, 'x2': 5.364, 'y2': 0.959, 'z2': 0.611,
        'n2': 3.051, 'cperp2': 0.970, 'R2out': 3.190, 'R2in': 0.558,
        'n2out': 16.731, 'n2in': 3.196,
        'rho3': 1743.049e10, 'x3': 0.478, 'y3': 0.267, 'z3': 0.252,
        'n3': 0.980, 'cperp3': 1.879, 'R3out': 2.204, 'R3in': 7.607,
        'n3out': -27.291, 'n3in': 1.630,
        'Sigma0': 0.103e10, 'Rd': 4.754, 'zd': 0.151,
        'Rcut': 4.688, 'nd': 1.536, 'md': 0.716
    }

    # local, does not change NumPy error settings for the rest of the program
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        sech = lambda x: 1 / np.cosh(x)
        R = np.sqrt(x**2 + y**2)
        r = np.sqrt(x**2 + y**2 + z**2)

        a = ((np.abs(x)/p['x1'])**p['c_perp'] + (np.abs(y)/p['y1'])**p['c_perp'])**(p['c_par']/p['c_perp'])
        a += (np.abs(z)/p['z1'])**p['c_par']
        a = a**(1/p['c_par'])
        a_plus = np.sqrt(((x + p['c']*z)/p['xc'])**2 + (y/p['yc'])**2)
        a_minus = np.sqrt(((x - p['c']*z)/p['xc'])**2 + (y/p['yc'])**2)
        rho_bar1 = (
            p['rho1'] * sech(a**p['m'])                         # Sormani et al. (2022), eq. (2)
            * (1 + p['alpha']*(np.exp(-a_plus**p['n']) + np.exp(-a_minus**p['n'])))
            * np.exp(-(r/p['rcut'])**2)
        )
        a2 = ((np.abs(x)/p['x2'])**p['cperp2'] + (np.abs(y)/p['y2'])**p['cperp2'])**(1/p['cperp2'])
        rho_bar2 = (
            p['rho2'] * np.exp(-a2**p['n2']) * sech(z/p['z2'])**2
            * np.exp(-(R/p['R2out'])**p['n2out']) * np.exp(-(p['R2in']/R)**p['n2in'])
        )
        a3 = ((np.abs(x)/p['x3'])**p['cperp3'] + (np.abs(y)/p['y3'])**p['cperp3'])**(1/p['cperp3'])
        rho_bar3 = (
            p['rho3'] * np.exp(-a3**p['n3']) * sech(z/p['z3'])**2
            * np.exp(-(R/p['R3out'])**p['n3out']) * np.exp(-(p['R3in']/R)**p['n3in'])
        )
        rho_disc = (
            p['Sigma0']/(4*p['zd'])
            * np.exp(-(R/p['Rd'])**p['nd']) * np.exp(-p['Rcut']/R)
            * sech(np.abs(z)/p['zd'])**p['md']
        )

        return rho_bar1 + rho_bar2 + rho_bar3 + rho_disc


def rho_spherical_sormani_gauss(radius, nodes_cos_theta=32, nodes_azimuth=32, disc_height_scale=10 * 0.151,
                                density=rho_sormani):
    """<rho_*>(r) [M_sun/kpc^3] for a scalar or an array of radii [kpc] (returns the same shape).

    nodes_cos_theta   : Gauss-Legendre nodes on each of the two mu-intervals
    nodes_azimuth     : Gauss-Legendre nodes in phi on [0, pi/2]
    disc_height_scale : [kpc] extent of the fine mu-interval, 10 z_d
    density           : rho_*(x, y, z) [M_sun/kpc^3]; default rho_sormani
    All radii at once: the density is evaluated on one array of shape (*shape(radius), 2 nodes_cos_theta, nodes_azimuth).
    """
    radius = np.asarray(radius, dtype=float)[..., None]                                  # (..., 1)

    # Gauss-Legendre nodes and weights on [-1, 1]
    legendre_nodes_mu, legendre_weights_mu = np.polynomial.legendre.leggauss(nodes_cos_theta)
    legendre_nodes_phi, legendre_weights_phi = np.polynomial.legendre.leggauss(nodes_azimuth)
    azimuth = 0.25 * np.pi * (legendre_nodes_phi + 1.0)                                  # nodes on [0, pi/2]
    weights_azimuth = legendre_weights_phi / 2.0                                         # (2/pi) (pi/4) w; sum = 1

    split = np.minimum(1.0, disc_height_scale / np.where(radius > 0, radius, np.inf))
    cos_theta = np.concatenate([0.5 * split * (legendre_nodes_mu + 1.0),
                                split + 0.5 * (1.0 - split) * (legendre_nodes_mu + 1.0)], axis=-1)
    weights_cos_theta = np.concatenate([0.5 * split * legendre_weights_mu,
                                        0.5 * (1.0 - split) * legendre_weights_mu], axis=-1)

    cylindrical_radius = (radius * np.sqrt(1.0 - cos_theta**2))[..., None]              # R, (..., 2 n_mu, 1)
    x = cylindrical_radius * np.cos(azimuth)                                             # (..., 2 n_mu, n_phi)
    y = cylindrical_radius * np.sin(azimuth)
    z = np.broadcast_to((radius * cos_theta)[..., None], x.shape)

    values = np.nan_to_num(density(x, y, z), nan=0.0, posinf=0.0)                       # R = 0 singularity
    averaged_density = np.einsum('...m,...mp,p->...', weights_cos_theta, values, weights_azimuth)
    return float(averaged_density) if averaged_density.ndim == 0 else averaged_density


def radial_gauss_legendre(panel_edges, nodes_per_panel=48):
    """Nodes r_i and weights w_i with  ∫ f(r) dr ≈ Σ_i w_i f(r_i)  over [panel_edges[0], panel_edges[-1]].
    Gauss-Legendre in ln r on each panel (dr = r d ln r), so the nodes are dense where the density changes fast."""
    legendre_nodes, legendre_weights = np.polynomial.legendre.leggauss(nodes_per_panel)
    log_edges = np.log(np.asarray(panel_edges, dtype=float))
    log_lower, log_upper = log_edges[:-1, None], log_edges[1:, None]                  # (panels, 1)
    half_width = 0.5 * (log_upper - log_lower)
    radius = np.exp(log_lower + half_width * (legendre_nodes + 1.0))                    # (panels, nodes)
    weights = half_width * legendre_weights * radius
    return radius.ravel(), weights.ravel()


@cache_function(enabled=lambda: CACHE["galactic_densities"]["compute_interaction_term"])
def compute_interaction_term(
    nfw_scale_density=0.566 * 1.78266192e-27 * 2.938e55 * 1e9,   # rho_s [kg/kpc^3] = 0.566 GeV/cm^3 (Cirelli et al. 2024)
    nfw_scale_radius=14.46,                                      # r_s [kpc] (Cirelli et al. 2024)
    halo_radius=200.0,                                           # R_200 [kpc]: M(< 200 kpc) = 1e12 M_sun (Cirelli et al. 2024, eq. 2.13)
    radius_min=0.001,                                            # [kpc] lower limit of the interaction integral
    radius_max=26.0,                                             # [kpc] upper limit of the interaction integral (stars confined within ~26 kpc)
    normalisation_radius_min=1e-5,                               # [kpc] lower limit of the stellar normalisation (mass below is < 1 M_sun)
    normalisation_radius_max=26.0,                               # [kpc] upper limit of the stellar normalisation (same as radius_max)
    panels_per_integral=16,                                      # geometric panels in r
    nodes_per_panel=48,                                          # Gauss-Legendre nodes per panel
    density_grid_min=0.1,
    density_grid_points=1000,
):
    def nfw_density(radius):
        scaled_radius = radius / nfw_scale_radius
        return nfw_scale_density / (scaled_radius * (1.0 + scaled_radius)**2)

    # stellar normalisation  ∫ 4 pi r^2 <rho_*> dr  [M_sun]
    radius, weights = radial_gauss_legendre(
        np.geomspace(normalisation_radius_min, normalisation_radius_max, panels_per_integral + 1), nodes_per_panel)
    rho_normalisation = np.sum(weights * 4 * np.pi * radius**2 * rho_spherical_sormani_gauss(radius))

    def stellar_number_density(radius):
        return rho_spherical_sormani_gauss(radius) / rho_normalisation

    # halo mass M(< R_200) [kg]
    concentration = halo_radius / nfw_scale_radius
    halo_mass = 4 * np.pi * nfw_scale_density * nfw_scale_radius**3 * (
        np.log1p(concentration) - concentration / (1.0 + concentration))

    # interaction  ∫ 4 pi r^2 rho_NFW n_* dr / M_halo   [kpc^-3 -> pc^-3]
    radius, weights = radial_gauss_legendre(
        np.geomspace(radius_min, radius_max, panels_per_integral + 1), nodes_per_panel)
    interaction = np.sum(weights * 4 * np.pi * radius**2 * nfw_density(radius) * stellar_number_density(radius))
    interaction *= 1e-9 / halo_mass

    # stellar mass between r_norm and R_200 [M_sun]
    radius, weights = radial_gauss_legendre(
        np.geomspace(normalisation_radius_max, halo_radius, panels_per_integral + 1), nodes_per_panel)
    outer_stellar_mass = np.sum(weights * 4 * np.pi * radius**2 * rho_spherical_sormani_gauss(radius))
    outer_stellar_fraction = outer_stellar_mass / rho_normalisation

    radius_grid = np.geomspace(density_grid_min, halo_radius, density_grid_points)
    return {
        "rho_normalisation": rho_normalisation,
        "interaction": interaction,
        "Mtot": halo_mass,
        "radius_grid": radius_grid,
        "stellar_density": stellar_number_density(radius_grid),
        "outer_stellar_mass" : outer_stellar_mass,
        "outer_stellar_fraction": outer_stellar_fraction
    }


if __name__ == "__main__":
    print(compute_interaction_term())