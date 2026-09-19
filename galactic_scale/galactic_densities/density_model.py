#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Milky Way stellar-dark matter interaction term.
Sormani et al. (2022) analytic stellar density model + NFW halo.
"""

import numpy as np
from scipy.integrate import quad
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

    np.seterr(over='ignore', divide='ignore', invalid='ignore')
    sech = lambda x: 1 / np.cosh(x)
    R = np.sqrt(x**2 + y**2)
    r = np.sqrt(x**2 + y**2 + z**2)

    a = ((np.abs(x)/p['x1'])**p['c_perp'] + (np.abs(y)/p['y1'])**p['c_perp'])**(p['c_par']/p['c_perp'])
    a += (np.abs(z)/p['z1'])**p['c_par']
    a = a**(1/p['c_par'])
    a_plus = np.sqrt(((x + p['c']*z)/p['xc'])**2 + (y/p['yc'])**2)
    a_minus = np.sqrt(((x - p['c']*z)/p['xc'])**2 + (y/p['yc'])**2)
    rho_bar1 = (
        p['rho1'] * sech(a)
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


def rho_spherical_sormani(r, n_theta=30, n_phi=60):
    """Spherically averaged rho*(r) [Msun/kpc^3]."""
    scalar_input = np.ndim(r) == 0
    r = np.atleast_1d(r)
    theta = np.linspace(0, np.pi, n_theta)
    phi = np.linspace(0, 2*np.pi, n_phi)
    sin_t = np.sin(theta)
    dOmega = np.outer(sin_t, np.ones_like(phi))
    dOmega /= np.sum(dOmega)
    rho_mean = []
    for rr in r:
        X = rr*np.outer(sin_t, np.cos(phi))
        Y = rr*np.outer(sin_t, np.sin(phi))
        Z = rr*np.outer(np.cos(theta), np.ones_like(phi))
        rho_vals = rho_sormani(X, Y, Z)
        rho_mean.append(np.sum(rho_vals * dOmega))
    rho_mean = np.array(rho_mean)
    return rho_mean[0] if scalar_input else rho_mean

@cache_function(enabled=lambda: CACHE["galactic_densities"]["NFW_density"])
def NFW_density(r_kpc, rho0_kpc3, rs_kpc):
    return rho0_kpc3 / ((r_kpc/rs_kpc)*(1+r_kpc/rs_kpc)**2)


def exponential(r, s):
    return np.exp(-r/s)


def safe_integrand(f):
    def wrapped(x):
        try:
            val = f(x)
            if np.isfinite(val):
                return float(val)
        except Exception:
            pass
        return 0.0
    return wrapped

@cache_function(enabled=lambda: CACHE["galactic_densities"]["compute_interaction_term"])
def compute_interaction_term(
    rho0_kpc3=0.566 * 1.78266192e-27 * 2.938e55 * 1e9,
    rs_kpc=14.46,
    Rvir_kpc=263.3,
    s_exp=0.2,
    r_min=0.001,
    r_max=26.0,
    r_norm_max=26.3,
    density_grid_min=0.1,
    density_grid_points=1000,
):
    """
    Spočítá interakční člen mezi Sormani hvězdnou hustotou a NFW halem.
    Vrací dict s rho_normalisation, interaction, Mtot, interaction_exp,
    radius_grid a stellar_density (hustotní distribuce hvězd na radius_grid).
    """
    rho_normalisation = quad(lambda r: 4*np.pi*r**2*rho_spherical_sormani(r), 0, r_norm_max)[0]

    def rho_sormani_normed_number(r, M_star_mean=1.0):
        return rho_spherical_sormani(r) / (rho_normalisation * M_star_mean)

    interaction_integrand = safe_integrand(
        lambda r: 4*np.pi*r**2 *
                  NFW_density(r, rho0_kpc3, rs_kpc) *
                  rho_sormani_normed_number(r, M_star_mean=1.0)
    )
    interaction, _ = quad(interaction_integrand, r_min, r_max, epsabs=1e-6, epsrel=1e-4)
    interaction *= 1e-9  # kg/kpc^3 -> kg/pc^3

    Mtot, _ = quad(lambda r: 4*np.pi*(r**2)*NFW_density(r, rho0_kpc3, rs_kpc), 0.01, Rvir_kpc)
    interaction /= Mtot

    exp_norm = quad(lambda x: 4*np.pi*x**2*exponential(x, s_exp), 0.01, 0.2, epsabs=1e-6, epsrel=1e-4)[0]
    interaction_exponential = safe_integrand(
        lambda r: 4*np.pi*r**2 *
                  NFW_density(r, rho0_kpc3, rs_kpc) *
                  exponential(r, s_exp) / exp_norm
    )
    interaction_exp, _ = quad(interaction_exponential, 0.001, 0.2, epsabs=1e-6, epsrel=1e-4)
    interaction_exp /= Mtot
    interaction_exp *= 1e-9

    radius_grid = np.logspace(np.log10(density_grid_min), np.log10(Rvir_kpc), density_grid_points)
    stellar_density = rho_sormani_normed_number(radius_grid)

    return {
        "rho_normalisation": rho_normalisation,
        "interaction": interaction,
        "Mtot": Mtot,
        #"interaction_exp": interaction_exp,
        "radius_grid": radius_grid,
        "stellar_density": stellar_density,
    }

if __name__ == "__main__":
    res = compute_interaction_term()
    print(res)