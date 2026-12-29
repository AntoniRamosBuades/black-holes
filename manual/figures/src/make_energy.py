"""Figures of the chapters on energy extraction and thermodynamics, and the cover figure.

Everything is computed from the Kerr and Schwarzschild formulas of the text, with G = c = M = 1.
Run with:  python make_energy.py
"""
import logging
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from figstyle import BLUE, RED, GREY, GREEN, GOLD, FIGDIR, save

logging.getLogger("fontTools").setLevel(logging.ERROR)

A0 = 0.96                       # spin of the worked example: r_+ = 1.28, M_irr = 0.8
LIGHT, PALE = "#dfe8f1", "#eef1f4"


# ---------------------------------------------------------------- Kerr formulas (M = 1)
def r_plus(a):
    return 1 + np.sqrt(1 - a**2)

def mirr(a):
    """Irreducible mass in units of M."""
    return np.sqrt(r_plus(a) / 2)

def equatorial(a, r):
    """Delta, g_tt, g_tphi, g_phiphi in the equatorial plane."""
    return r**2 - 2*r + a**2, -(1 - 2/r), -2*a/r, r**2 + a**2 + 2*a**2/r

def omegas(a, r):
    """Omega_-, omega, Omega_+ in the equatorial plane."""
    D, gtt, gtp, gpp = equatorial(a, r)
    om, s = -gtp/gpp, np.sqrt(np.maximum(D, 0))/gpp
    return om - s, om, om + s

def trajectory(a, E, L, mu, r0, w0, phi0, s_end, r_stop):
    """Equatorial geodesic (r, phi) in ingoing coordinates, regular at the horizon; w = r^2 dr/dlambda."""
    T = L - a*E
    def rhs(s, y):
        r, w, _ = y
        D, P, K = r**2 - 2*r + a**2, (r**2 + a**2)*E - a*L, mu**2*r**2 + T**2
        dR = 2*P*2*r*E - (2*r - 2)*K - D*2*mu**2*r
        dphi = T + (a*K/(P - w) if w <= 0 else a*(P + w)/D)
        return [w, dR/2, dphi]
    far = lambda s, y: y[0] - r_stop[1]
    near = lambda s, y: y[0] - r_stop[0]
    far.terminal = near.terminal = True
    sol = solve_ivp(rhs, (0, s_end), [r0, w0, phi0], rtol=1e-9, atol=1e-10, events=[far, near], max_step=0.02)
    r, phi = sol.y[0], sol.y[2]
    z = (r + 1j*a)*np.exp(1j*phi)               # Kerr-Schild x + iy
    return z.real, z.imag, r


# ---------------------------------------------------------------- chapter 6
def rotation_arrow(ax, R, t1, t2, **kw):
    t = np.radians(np.linspace(t1, t2, 60))
    ax.plot(R*np.cos(t), R*np.sin(t), **kw)
    ax.annotate("", xy=(R*np.cos(t[-1]), R*np.sin(t[-1])), xytext=(R*np.cos(t[-4]), R*np.sin(t[-4])),
                arrowprops=dict(arrowstyle="-|>", color=kw.get("color", "k"), lw=kw.get("lw", 1)))

def fig_ergosphere():
    a, th = A0, np.linspace(0, 2*np.pi, 721)
    rp, re = r_plus(a), 1 + np.sqrt(1 - a**2*np.cos(th)**2)
    point = lambda r, th: (np.sqrt(r**2 + a**2)*np.sin(th), r*np.cos(th))      # Kerr-Schild coordinates
    side = lambda r: point(r, th)
    fig, (A, B) = plt.subplots(1, 2, figsize=(6.2, 2.9))
    A.fill(*side(re), color=LIGHT); A.plot(*side(re), color=BLUE)
    A.fill(*side(rp), color="0.15")
    A.plot([0, 0], [1.28, 2.2], color=GREY, lw=1); A.plot([0, 0], [-1.28, -1.75], color=GREY, lw=1)
    t = np.linspace(-0.3*np.pi, 1.45*np.pi, 60)
    A.plot(0.32*np.cos(t), 1.95 + 0.1*np.sin(t), color=RED, lw=1.2)
    A.annotate("", xy=(0.32*np.cos(-0.3*np.pi) + .06, 1.95 + 0.1*np.sin(-0.3*np.pi) + .02), xytext=(0.05, 1.85),
               arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.2))
    A.text(0.42, 1.95, r"$J$", color=RED, va="center")
    A.text(0, 0, "black hole", color="w", ha="center", va="center")
    A.annotate("ergosphere", xy=(-1.85, 0.25), xytext=(-2.5, 1.45), color=BLUE, ha="center",
               arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    A.annotate("static limit\n" r"$r=r_e(\theta)$", xy=point(1 + np.sqrt(1 - a**2*np.cos(1.1)**2), 1.1), xytext=(2.75, 1.55), ha="center", va="center", arrowprops=dict(arrowstyle="-", color="0.3", lw=0.8, shrinkB=0))
    A.annotate("horizon\n" r"$r=r_+$", xy=point(rp, 2.2), xytext=(2.45, -1.45),
               ha="center", va="center", arrowprops=dict(arrowstyle="-", color="0.3", lw=0.8, shrinkB=0))
    A.set(xlim=(-3.2, 3.5), ylim=(-2.1, 2.4), title="(a) side view")
    Rp, Re = np.sqrt(rp**2 + a**2), np.sqrt(4 + a**2)
    B.add_patch(Circle((0, 0), Re, fc=LIGHT, ec=BLUE, lw=1.5)); B.add_patch(Circle((0, 0), Rp, fc="0.15"))
    rotation_arrow(B, 1.05, -50, 230, color="w", lw=1.2)
    rotation_arrow(B, 1.9, 60, 120, color=RED, lw=1.5); rotation_arrow(B, 1.9, 240, 300, color=RED, lw=1.5)
    B.plot(0, 0, "o", color="w", ms=3); B.text(0.12, 0.1, r"$\Omega_{\rm H}$", color="w")
    B.text(2.45, 0, "ergosphere", color=BLUE, va="center"); B.plot([1.95, 2.42], [0, 0], color=BLUE, lw=0.8)
    B.set(xlim=(-2.5, 4.1), ylim=(-2.4, 2.4), title="(b) view from above")
    for x in (A, B):
        x.set_aspect("equal"); x.axis("off"); x.title.set_fontsize(10)
    fig.tight_layout(w_pad=0.5)
    save(fig, "energy-ergosphere")

def fig_omega():
    a, rp = A0, r_plus(A0)
    r = rp + np.linspace(0, 1, 900)**2*(5 - rp)
    lo, om, hi = omegas(a, r)
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    ax.fill_between(r, lo, hi, color=LIGHT)
    ax.axvspan(0.9, rp, color="0.88"); ax.axvline(rp, color="0.15", lw=1.2); ax.axvline(2, color=GREY, ls="--", lw=1)
    ax.axhline(0, color="0.3", lw=0.7)
    ax.plot(r, hi, color=BLUE); ax.plot(r, lo, color=RED); ax.plot(r, om, color=GREEN, ls="-.")
    ax.plot(rp, a/(2*rp), "o", color="k", zorder=5)
    ax.text(rp - .06, a/(2*rp) + .012, r"$\Omega_{\rm H}$", ha="right")
    ax.text(3.6, 0.243, r"$\Omega_+$ (light, co-rotating)", color=BLUE, ha="left")
    ax.text(4.95, -0.152, r"$\Omega_-$ (light, counter-rotating)", color=RED, ha="right", va="top")
    ax.text(2.55, 0.115, r"$\omega$ (zero angular momentum)", color=GREEN)
    ax.text(1.64, -0.045, "ergosphere", ha="center", va="top", fontsize=9)
    ax.text(2.05, 0.41, "static limit", color=GREY, fontsize=9); ax.text(1.09, -0.17, "horizon", rotation=90, ha="center", fontsize=9)
    ax.set(xlim=(0.9, 5), ylim=(-0.2, 0.45), xlabel=r"$r/M$", ylabel=r"$M\,\mathrm{d}\phi/\mathrm{d}t$")
    save(fig, "energy-omega")

def fig_negative():
    a, rp = A0, r_plus(A0)
    r = rp + np.linspace(0, 1, 1200)**2*(6 - rp)
    D, _, _, gpp = equatorial(a, r); _, om, _ = omegas(a, r)
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    ax.axvspan(rp, 2, color=LIGHT); ax.plot([rp, 6], [0, 0], color="0.3", lw=0.7); ax.plot([rp, 6], [1, 1], color=GREY, lw=0.7, ls=":")
    for L, col, ls in ((2.0, BLUE, "-"), (0.0, GREEN, "-."), (-2.0, GOLD, "--"), (-5.0, RED, "-")):
        V = om*L + np.sqrt(D/gpp*(1 + L**2/gpp))
        ax.plot(r, V, color=col, ls=ls)
        if L < 0:
            i = V < 0
            ax.fill_between(r[i], V[i], 0, color=col, alpha=0.18, lw=0)
        ax.text(rp - .05, V[0], rf"$L={L:.0f}\mu M$", color=col, ha="right", va="center", fontsize=9)
    ax.axvline(rp, color="0.15", lw=1.2); ax.axvline(2, color=GREY, ls="--", lw=1)
    ax.text(2.05, -1.75, "static limit", color=GREY, fontsize=9); ax.text(5.95, 1.08, r"$E=\mu$", ha="right", color=GREY, fontsize=9)
    ax.text(3.0, -0.55, "bound states of negative energy:\nshaded areas, only inside the ergosphere", fontsize=9, va="center")
    ax.set(xlim=(0.25, 6), ylim=(-2.05, 1.75), xlabel=r"$r/M$", ylabel=r"$V_L/\mu$")
    save(fig, "energy-negative")

def penrose_numbers(a=A0, r=1.5):
    """Particle from rest at infinity, turning point r, decay into two photons."""
    D, gtt, gtp, gpp = equatorial(a, r); lo, om, hi = omegas(a, r)
    L0 = brentq(lambda L: om*L + np.sqrt(D/gpp*(1 + L**2/gpp)) - 1, 0, 5)
    E2 = 0.5*(1 + np.sqrt(1 + gtt)); E1 = 1 - E2
    assert abs(E1/lo + E2/hi - L0) < 1e-12
    return L0, E1, E1/lo, E2, E2/hi

def fig_penrose():
    a, rp, rs = A0, r_plus(A0), 1.5
    L0, E1, L1, E2, L2 = penrose_numbers()
    phi0 = -np.pi/2 - np.arctan2(a, rs)
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    Rp, Re = np.sqrt(rp**2 + a**2), np.sqrt(4 + a**2)
    ax.add_patch(Circle((0, 0), Re, fc=LIGHT, ec=BLUE, lw=1.2)); ax.add_patch(Circle((0, 0), Rp, fc="0.15", zorder=3))
    x, y, r = trajectory(a, 1, L0, 1, rs, 0, phi0, -50, (0.5, 14)); ax.plot(x, y, color=BLUE, zorder=4)
    i = np.argmin(abs(r - 5.5)); ax.annotate("", xy=(x[i-3], y[i-3]), xytext=(x[i+3], y[i+3]), arrowprops=dict(arrowstyle="-|>", color=BLUE))
    ax.text(x[i] - .2, y[i] - .35, r"$E_0=\mu_0$", color=BLUE, ha="right", va="top")
    x, y, r = trajectory(a, E2, L2, 0, rs, 0, phi0, 50, (0.5, 14)); ax.plot(x, y, color=GREEN, ls="-", lw=2, zorder=4)
    i = np.argmin(abs(r - 4.6)); ax.annotate("", xy=(x[i+4], y[i+4]), xytext=(x[i-4], y[i-4]), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
    ax.text(x[i] + .3, y[i] - .1, r"$E_2=1.077\,\mu_0$", color=GREEN, va="top")
    x, y, r = trajectory(a, E1, L1, 0, rs, 0, phi0, 200, (rp, 14)); ax.plot(x, y, color=RED, lw=2, zorder=6)
    xm, ym = x[len(x)//2], y[len(y)//2]
    ax.annotate(r"$E_1=-0.077\,\mu_0$", xy=(xm, ym), xytext=(3.0, -3.2), color=RED, zorder=7,
                arrowprops=dict(arrowstyle="-", color="0.3", lw=0.6))
    z0 = (rs + 1j*a)*np.exp(1j*phi0); ax.plot(z0.real, z0.imag, "o", color="k", ms=5, zorder=8)
    ax.text(0, 0, "black hole", color="w", ha="center", va="center", zorder=5, fontsize=9)
    rotation_arrow(ax, 1.25, 50, 130, color="w", lw=1.2, zorder=5)
    ax.annotate("ergosphere", xy=(-1.45, 1.35), xytext=(-3.6, 2.3), color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    ax.set_aspect("equal"); ax.axis("off"); ax.set(xlim=(-4.0, 6.4), ylim=(-3.8, 3.6))
    save(fig, "energy-penrose")

def extraction_path(x):
    """M(J) when the hole absorbs photons of negative energy emitted at r = r_+ + x (2 - r_+)."""
    def rhs(s, y):
        M, J = y[0], -s
        a = min(J/M**2, 1.0); rp = r_plus(a)
        rr = rp + x*(2 - rp)
        return [-omegas(a, rr)[0]/M]
    J = np.linspace(0, 1, 401)
    if x == 0:                                  # reversible: M_irr = 1/sqrt(2) constant
        return J, np.sqrt(0.5 + J**2/2)
    sol = solve_ivp(rhs, (-1, 0), [1.0], rtol=1e-9, atol=1e-11, dense_output=True, max_step=0.01)
    return J, sol.sol(-J)[0]

def fig_mirr():
    fig, (A, B) = plt.subplots(1, 2, figsize=(6.3, 3.1))
    J = np.linspace(0, 1.3, 400)
    A.fill_between(J, 0.5, np.sqrt(J), color="0.88")
    for m in (0.5, 0.6, 0.8, 0.9):
        JJ = np.linspace(0, 2*m*m, 200); A.plot(JJ, np.sqrt(m*m + JJ**2/(4*m*m)), color=GREY, lw=0.8)
    A.plot(J, np.sqrt(J), color="k", lw=1.2)
    for x, col, ls in ((0, BLUE, "-"), (0.1, GREEN, "-."), (0.5, RED, "--")):
        JJ, M = extraction_path(x); A.plot(JJ, M, color=col, ls=ls, lw=2)
        A.text(-0.03, M[0], f"{M[0]:.3f}", color=col, ha="right", va="center", fontsize=9)
    A.plot(1, 1, "o", color="k", ms=5)
    A.text(0.72, 0.62, "no horizon:\n" r"$J>M^2$", ha="center", fontsize=9)
    A.set(xlim=(0, 1.1), ylim=(0.5, 1.08), xlabel=r"$J/M_0^2$", title="(a) extraction paths", yticks=[0.5, 0.6, 1.0])
    A.set_ylabel(r"$M/M_0$", labelpad=18)
    a = np.linspace(0, 1, 500)**0.5
    B.plot(a, 100*(1 - mirr(a)), color=BLUE)
    rmb = 2 - a + 2*np.sqrt(1 - a); i = rmb < 2
    B.plot(a[i], 50*(np.sqrt(2/rmb[i]) - 1), color=RED, ls="--")
    B.plot([1, 1], [100*(1 - .5**.5), 50*(2**.5 - 1)], "o", color="k", ms=4)
    B.text(0.985, 29.8, "29.3", ha="right", va="bottom", fontsize=9); B.text(0.955, 20.9, "20.7", ha="right", va="bottom", fontsize=9)
    B.text(0.40, 9, "rotational energy\n" r"$1-M_{\rm irr}/M$", color=BLUE, ha="center")
    B.annotate("gain of one\nPenrose decay", xy=(0.975, 11.8), xytext=(0.72, 17.5), color=RED, ha="right", fontsize=9, arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
    B.set(xlim=(0, 1.02), ylim=(0, 32), xlabel=r"$a/M$", ylabel="per cent", title="(b) limits")
    for x in (A, B): x.title.set_fontsize(10)
    fig.tight_layout(w_pad=1.5)
    save(fig, "energy-mirr")


# ---------------------------------------------------------------- chapter 7
def fig_horizon():
    """Event horizon of two concentric null shells: flat, then mass M1, then mass M2 = 1."""
    M1, M2, v1, v2 = 0.6, 1.0, 0.0, 9.0
    s = solve_ivp(lambda v, r: 0.5*(1 - 2*M1/r), (v2, v1), [2*M2], rtol=1e-10, atol=1e-12, dense_output=True)
    vb = np.linspace(v1, v2, 300); rb = s.sol(vb)[0]; r1 = rb[0]
    v0 = v1 - 2*r1; va = np.linspace(v0, v1, 50); vc = np.linspace(v2, 15, 50)
    v = np.r_[va, vb, vc]; r = np.r_[(va - v0)/2, rb, 2*M2 + 0*vc]
    print(f"two shells: horizon starts at v={v0:.3f}, r at first shell {r1:.4f}")
    fig, (A, B) = plt.subplots(1, 2, figsize=(6.3, 3.0))
    t = v - r
    A.fill_betweenx(t, 0, r, color="0.85"); A.plot(r, t, color=BLUE, lw=2)
    rr = np.linspace(0, 6, 50)
    for vs, lab in ((v1, r"shell $M_1$"), (v2, r"shell $M_2-M_1$")):
        rin = rr; A.plot(rin, vs - rin, color=GOLD, lw=1.5, ls="--")
    turn = dict(rotation=-45, transform_rotates_text=True, rotation_mode="anchor", ha="center", fontsize=9, color=GOLD)
    A.text(3.4, -3.0, r"first shell, $v=v_1$", **turn)
    A.text(3.4, 6.0, r"second shell, $v=v_2$", **turn)
    A.plot([2*M1]*2, [v1 - 2*M1, v2 - 2*M1], color=RED, lw=1.2, ls=":")
    A.annotate(r"$r=2M_1$", xy=(1.2, 3.2), xytext=(2.6, 3.0), color=RED, va="center", fontsize=9, arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
    A.annotate("event horizon", xy=(2, 10.2), xytext=(2.5, 10.2), color=BLUE, va="center", arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    A.text(0.12, 11.4, "black hole", fontsize=9)
    A.set(xlim=(0, 5), ylim=(-5, 12.6), xlabel=r"$r/M_2$", ylabel=r"$(v-r)/M_2$", title="(a) spacetime diagram")
    B.plot(v, (r/2)**2, color=BLUE, lw=2)
    B.plot([v1, v1, v2, v2, 15], [0, M1**2, M1**2, M2**2, M2**2], color=RED, lw=1.2, ls=":")
    for vs in (v1, v2): B.axvline(vs, color=GOLD, ls="--", lw=1)
    B.text(v1 + .25, 1.12, r"$v_1$", color=GOLD); B.text(v2 + .25, 1.12, r"$v_2$", color=GOLD)
    B.annotate("event horizon", xy=(3.2, 0.418), xytext=(0.4, 0.80), color=BLUE, fontsize=9, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    B.text(4.7, 0.30, r"$(M_1/M_2)^2$", color=RED, ha="center", va="top", fontsize=9)
    B.set(xlim=(-5, 14), ylim=(0, 1.2), xlabel=r"$v/M_2$", ylabel=r"$A/16\pi M_2^2$", title="(b) area")
    for x in (A, B): x.title.set_fontsize(10)
    fig.tight_layout(w_pad=1.5)
    save(fig, "thermo-horizon")

def fig_merger():
    q = np.linspace(0.02, 1, 300)
    b = 100*(1 - np.sqrt(1 + q**2)/(1 + q)); s = 100*(1 - np.sqrt((1 + q**2)/2)/(1 + q))
    fig, ax = plt.subplots(figsize=(5.6, 2.75))
    ax.semilogy(q, s, color=RED, ls="--"); ax.semilogy(q, b, color=BLUE)
    ax.fill_between(q, b, 200, color="0.93", lw=0)
    ax.errorbar(29/36, 100*3/65, yerr=100*0.5/65, fmt="o", color="k", ms=5, capsize=3)
    ax.text(29/36 - .02, 100*3/65, "GW150914", ha="right", va="center")
    ax.plot(1, 0.1, "s", color=GREEN, ms=6, clip_on=False, zorder=5); ax.text(0.97, 0.1, "head-on collision from rest (order of magnitude)", color=GREEN, ha="right", va="center", fontsize=9)
    ax.text(0.20, 9.5, "area bound, no spins", color=BLUE, va="top")
    ax.text(0.20, 60, "area bound, extremal initial spins, final spin zero", color=RED, fontsize=9)
    ax.set(xlim=(0, 1.02), ylim=(0.05, 100), xlabel=r"mass ratio $M_2/M_1$", ylabel=r"$E_{\rm rad}/(M_1+M_2)$ in per cent",
           yticks=[0.1, 1, 10, 100], yticklabels=["0.1", "1", "10", "100"])
    save(fig, "thermo-merger")

def fig_kappa():
    fig, (A, B) = plt.subplots(1, 2, figsize=(6.3, 2.9))
    r = 2 + np.linspace(0.0, 1, 600)**3*6
    f = 1 - 2/r
    with np.errstate(divide="ignore"):
        A.plot(r, 1/(r**2*np.sqrt(f)), color=RED, ls="--")
    A.plot(r, np.sqrt(f), color=GREY, ls="-."); A.plot(r, 1/r**2, color=BLUE)
    A.plot(2, 0.25, "o", color=BLUE, clip_on=False, zorder=5)
    A.text(2.35, 1.0, r"local force $\mu M/r^2\!\sqrt{f}$", color=RED); A.text(5.2, 0.69, r"redshift $\sqrt{f}$", color=GREY)
    A.text(4.4, 0.11, "force at infinity", color=BLUE); A.annotate(r"$1/4M$", xy=(2, 0.25), xytext=(3.4, 0.36), color=BLUE, va="center", arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    A.set(xlim=(2, 8), ylim=(0, 1.2), xlabel=r"$r/M$", ylabel=r"force $\times\, M/\mu$, and $\sqrt{f}$", title="(a) Schwarzschild")
    x = 1 - np.linspace(0, 1, 800)**2; s = np.sqrt(1 - x**2)
    B.plot(x, s/(2*(1 + s)), color=BLUE); B.plot(x, s/(1 + s)**2, color=GOLD, ls="--"); B.plot(x, x/(2*(1 + s)), color=GREEN, ls="-.")
    B.text(0.40, 0.190, r"$M\kappa$, Kerr", color=BLUE, ha="right"); B.text(0.40, 0.27, r"$M\kappa$, Reissner–Nordström", color=GOLD, ha="center")
    B.text(0.77, 0.33, r"$M\Omega_{\rm H}$, Kerr", color=GREEN, ha="right")
    B.set(xlim=(0, 1.01), ylim=(0, 0.52), xlabel=r"$a/M$ or $Q/M$", title="(b) charge and spin")
    for z in (A, B): z.title.set_fontsize(10)
    fig.tight_layout(w_pad=1.5)
    save(fig, "thermo-kappa")

def fig_cigar():
    """Isometric embedding of the (tau, r) plane of Euclidean Schwarzschild in flat space."""
    x = np.linspace(0, np.sqrt(8), 4000); r = 2 + x**2                 # r - 2 = x^2 resolves the tip
    f = 1 - 2/r; rad = 4*np.sqrt(f)
    dzdx = np.zeros_like(x); dzdx[1:] = np.sqrt((1 - 16/r[1:]**4)/f[1:])*2*x[1:]
    z = np.r_[0, np.cumsum((dzdx[1:] + dzdx[:-1])/2*np.diff(x))]
    e = 0.28                                                           # foreshortening of the circles
    fig, ax = plt.subplots(figsize=(5.8, 2.7))
    th = np.linspace(0, 2*np.pi, 200)
    ax.fill(np.r_[z, z[-1] + e*rad[-1]*np.sin(th[:100]), z[::-1]], np.r_[rad, rad[-1]*np.cos(th[:100]), -rad[::-1]], color=LIGHT, lw=0)
    for rr in (2.1, 2.5, 3, 4, 6, 8):
        i = np.argmin(abs(r - rr))
        ax.plot(z[i] + e*rad[i]*np.sin(th[:101]), rad[i]*np.cos(th[:101]), color=BLUE, lw=0.8)
    i = -1
    ax.plot(z[i] + e*rad[i]*np.sin(th), rad[i]*np.cos(th), color=RED, lw=1.6)
    for p in np.linspace(0, np.pi, 7):
        ax.plot(z + e*rad*np.sin(p), rad*np.cos(p), color=GREY, lw=0.6)
    ax.plot(0, 0, "o", color="k", ms=5); ax.text(-0.3, 0, "horizon\n" r"$r=2M$", ha="right", va="center")
    ax.annotate(r"Euclidean time $\tau$," "\n" r"period $2\pi/\kappa=8\pi M$", xy=(z[-1] + e*rad[-1], 0.4), xytext=(z[-1] + 1.8, 0.4),
                color=RED, va="center", arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
    ax.annotate("", xy=(8.2, -4.6), xytext=(3.2, -4.6), arrowprops=dict(arrowstyle="-|>", color="0.3"))
    ax.text(3.0, -4.6, r"$r$ increases", ha="right", va="center")
    ax.set_aspect("equal"); ax.axis("off"); ax.set(xlim=(-2.4, z[-1] + 6.6), ylim=(-5, 4))
    save(fig, "thermo-cigar")

def transmission(w, l, s):
    """Greybody factor of Schwarzschild for massless waves of spin s = 1 or 2 (Regge-Wheeler equation)."""
    lam, k, R = l*(l + 1), 1 - s*s, max(60/w, 60.0)
    def rhs(r, y):
        f = 1 - 2/r
        return [y[1]/f, (f*(lam/r**2 + 2*k/r**3) - w*w)*y[0]/f]
    y = solve_ivp(rhs, (2 + 1e-6, R), [1 + 0j, -1j*w], rtol=1e-8, atol=1e-10, method="DOP853").y[:, -1]
    def wave(sg):                                                      # asymptotic series of exp(sg i w r_*) F(r)
        c = [1 + 0j]
        for n in range(1, 14):
            t = ((n - 1)*n - lam)*c[n - 1] - ((2*(n - 2)*n + 2*k)*c[n - 2] if n > 1 else 0)
            c.append(t/(2j*sg*w*n))
        F = sum(cn*R**-n for n, cn in enumerate(c)); dF = sum(-n*cn*R**(-n - 1) for n, cn in enumerate(c))
        return F, 1j*sg*w*F + (1 - 2/R)*dF
    (Fi, Di), (Fo, Do) = wave(-1), wave(1)
    B = np.linalg.solve(np.array([[Fi, Fo], [Di, Do]]), y)[0]
    return 1/abs(B)**2

def fig_spectrum():
    w = np.linspace(0.01, 0.62, 110)
    planck = 1/(np.exp(8*np.pi*w) - 1)
    def power(s):
        out = 0*w
        for l in range(s, s + 3):
            out += 2*(2*l + 1)*np.array([transmission(x, l, s) for x in w])*w*planck/(2*np.pi)
        return out
    ph, gr = power(1), power(2)
    bb = 16*np.pi*w**3*planck/(4*np.pi**2)                             # two polarisations, area 16 pi
    tot = [np.trapezoid(y, w) for y in (ph, gr, bb)]
    print("power x G^2M^2/(hbar c^6): photons %.3e, gravitons %.3e, horizon-area black body %.3e (exact %.3e)" % (*tot, 1/(15360*np.pi)))
    fig, ax = plt.subplots(figsize=(5.6, 2.65))
    ax.plot(w, 1e4*bb, color=GREY, ls="--"); ax.plot(w, 1e4*ph, color=BLUE); ax.plot(w, 1e4*gr, color=RED, ls="-.")
    ax.text(0.285, 1.75, "photons", color=BLUE); ax.text(0.445, 0.28, "gravitons", color=RED, ha="left")
    ax.text(0.008, 1.22, "black body with\nthe horizon area", color=GREY, ha="left", va="bottom", fontsize=9)
    ax.set(xlim=(0, 0.6), ylim=(0, None), xlabel=r"$GM\omega/c^3$", ylabel=r"$\mathrm{d}P/\mathrm{d}\omega$  $(10^{-4}\,\hbar c^3/GM)$")
    save(fig, "thermo-spectrum")


# ---------------------------------------------------------------- cover
def fig_cover():
    """Equatorial light rays around a Kerr hole with a = 0.95 M, arriving parallel from the left."""
    a = 0.95; rp = r_plus(a); W, H = 9.2, 4.68
    fig = plt.figure(figsize=(5.5, 2.8)); ax = fig.add_axes([0, 0, 1, 1])
    for b in np.arange(-8.75, 9, 0.5):
        z0 = -40 + 1j*b; r0 = np.sqrt(abs(z0)**2 - a**2)
        phi0 = np.angle(z0) - np.arctan2(a, r0)
        # b > 0 passes above and moves clockwise: L = -b E
        L = -b; R = ((r0**2 + a**2) - a*L)**2 - (r0**2 - 2*r0 + a**2)*(L - a)**2
        x, y, r = trajectory(a, 1.0, L, 0, r0, -np.sqrt(R), phi0, 20, (rp*0.98, 60))
        hit = r[-1] < 2
        ax.plot(x, y, color=RED if hit else BLUE, lw=0.9, alpha=0.95 if hit else 0.8, solid_capstyle="round")
    ax.add_patch(Circle((0, 0), np.sqrt(rp**2 + a**2), fc="k", ec="k", zorder=5))
    ax.set_aspect("equal"); ax.set(xlim=(-W, W), ylim=(-H, H)); ax.axis("off")
    fig.savefig(FIGDIR / "cover.pdf", metadata={"CreationDate": None}, bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    for make in (fig_ergosphere, fig_omega, fig_negative, fig_penrose, fig_mirr,
                 fig_horizon, fig_merger, fig_kappa, fig_cigar, fig_spectrum, fig_cover):
        make()
