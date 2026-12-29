"""Figures of chapters 3 (Schwarzschild) and 4 (Reissner-Nordstrom).

Usage: python make_static.py            # all the figures
       python make_static.py sch_kruskal rn_tower   # some of them
All the lengths are in units of the mass M.
"""
import logging
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from figstyle import BLUE, RED, GREY, GREEN, GOLD, save

logging.getLogger("fontTools").setLevel(logging.ERROR)
PI = np.pi


# ---- helpers ------------------------------------------------------------------
def zigzag(ax, x, y, amp=0.035, wavelength=0.14, **kw):
    """Draw a zigzag line along the curve (x, y): the symbol of a singularity."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    n = max(2, int(round(s[-1] / wavelength)) * 2)
    si = np.linspace(0, s[-1], n + 1)
    xi, yi = np.interp(si, s, x), np.interp(si, s, y)
    tx, ty = np.gradient(xi), np.gradient(yi)
    norm = np.hypot(tx, ty)
    off = amp * np.where(np.arange(n + 1) % 2 == 0, 1, -1)
    off[0] = off[-1] = 0
    kw = {"color": "k", "lw": 1.1, "solid_joinstyle": "miter", **kw}
    ax.plot(xi - off * ty / norm, yi + off * tx / norm, **kw)


def bare(ax):
    ax.set_aspect("equal")
    ax.axis("off")


def compact(uh, vh):
    """Kruskal null coordinates -> (R, T) of the Penrose diagram."""
    a, b = np.arctan(uh), np.arctan(vh)
    return b - a, b + a


# ---- Schwarzschild --------------------------------------------------------------
def rstar(r):
    return r + 2 * np.log(np.abs(r / 2 - 1))


def product(r):
    """uh*vh = (1 - r/2) exp(r/2)."""
    return (1 - r / 2) * np.exp(r / 2)


def sch_ef():
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    r = np.linspace(1e-3, 6, 4001)
    for v0 in np.arange(-2, 14.1, 2):                    # ingoing rays: v = const
        ax.plot(r, v0 - r, color=RED, lw=0.7, ls="--")
    for u0 in np.arange(-13, 12.1, 2.5):                 # outgoing rays: u = const
        for part in (r < 1.99999, r > 2.00001):
            rr = r[part]
            ax.plot(rr, u0 + 2 * rstar(rr) - rr, color=BLUE, lw=0.9)
    ax.axvline(2, color="k", lw=1.6)
    zigzag(ax, [0, 0], [-1, 7], amp=0.05, wavelength=0.22)
    for rc in (0.6, 1.25, 2.0, 3.0, 4.4):                # future light cones
        tc, h = 2.6, 0.62
        slope = (1 + 2 / rc) / (1 - 2 / rc) if rc != 2 else np.inf   # d tbar/dr, outgoing
        out = np.array([1 / slope, 1.0]) if rc > 2 else (np.array([0, 1.0]) if rc == 2 else np.array([1, slope]))
        if rc < 2:
            out = -out if out[0] > 0 else out
        out = out / np.hypot(*out) * h * 1.15
        inn = np.array([-1, 1]) / np.sqrt(2) * h * 1.15
        ax.fill([rc, rc + out[0], rc + inn[0]], [tc, tc + out[1], tc + inn[1]], color=GOLD, alpha=0.75, lw=0, zorder=5)
        ax.plot([rc + out[0], rc, rc + inn[0]], [tc + out[1], tc, tc + inn[1]], color="k", lw=0.9, zorder=6)
    box = dict(facecolor="white", edgecolor="none", pad=1.2)
    ax.text(4.75, 5.9, "outgoing", color=BLUE, bbox=box, fontsize=9)
    ax.text(4.75, 0.2, "ingoing", color=RED, bbox=box, fontsize=9)
    ax.text(2.07, -0.75, r"$r=2M$", bbox=box, fontsize=9.5)
    ax.text(0.16, -0.75, r"$r=0$", bbox=box, fontsize=9.5)
    ax.set(xlim=(-0.08, 6), ylim=(-1, 7), xlabel=r"$r/M$", ylabel=r"$\bar t/M=(v-r)/M$")
    save(fig, "sch_ef")


def sch_kruskal():
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    lim = 2.6
    s = np.linspace(-3, 3, 800)
    for r in (2.4, 2.8, 3.2):                            # hyperbolas in I and I'
        k = np.sqrt(-product(r))
        for sg in (1, -1):
            ax.plot(sg * k * np.cosh(s), k * np.sinh(s), color=GREY, lw=0.9)
    for r in (1.2, 1.7):                                 # hyperbolas in II and II'
        k = np.sqrt(product(r))
        for sg in (1, -1):
            ax.plot(k * np.sinh(s), sg * k * np.cosh(s), color=GREY, lw=0.9)
    x = np.linspace(-lim, lim, 600)
    for sg in (1, -1):
        y = sg * np.sqrt(1 + x**2)
        ax.fill_between(x, y, sg * 2.9, color="0.9", lw=0)
        zigzag(ax, x, y, amp=0.035, wavelength=0.15)
    for t in (-4, -2, 0, 2, 4):                          # straight lines t = const
        m = np.tanh(t / 4)
        ax.plot([-lim, lim], [-m * lim, m * lim], color=RED, lw=0.9, ls="--")
        e = 1 / np.sqrt(1 - m**2)
        ax.plot([-m * e, m * e], [-e, e], color=RED, lw=0.9, ls="--")
    ax.plot([-lim, lim], [-lim, lim], color=BLUE, lw=1.8)
    ax.plot([-lim, lim], [lim, -lim], color=BLUE, lw=1.8)
    box = dict(facecolor="white", edgecolor="none", pad=1.0)
    for txt, p in (("I", (0.62, 0.17)), ("II", (0.13, 0.62)), ("I$'$", (-0.62, 0.17)), ("II$'$", (0.14, -0.66))):
        ax.text(*p, txt, fontsize=13, weight="bold", ha="center", va="center", bbox=box, zorder=9)
    ax.text(1.55, 1.36, r"$r=2M,\ t=+\infty$", color=BLUE, rotation=45, rotation_mode="anchor", fontsize=8.5, bbox=box)
    ax.text(1.42, -1.62, r"$r=2M,\ t=-\infty$", color=BLUE, rotation=-45, rotation_mode="anchor", fontsize=8.5, bbox=box)
    for t in (-4, -2, 0, 2, 4):
        ax.text(lim + 0.04, lim * np.tanh(t / 4), rf"$t={t}M$" if t else r"$t=0$", color=RED, fontsize=8.5, va="center")
    for r in (2.4, 2.8, 3.2):
        k = np.sqrt(-product(r))
        ax.text(k, -0.2, f"{r}", color="0.25", fontsize=8, ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    for r in (1.2, 1.7):
        k = np.sqrt(product(r))
        ax.text(-0.3, np.sqrt(k**2 + 0.09), f"{r}", color="0.25", fontsize=8, ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    ax.text(0.0, 1.85, "singularity $r=0$", ha="center", fontsize=9)
    ax.text(0.0, -1.95, "singularity $r=0$", ha="center", fontsize=9)
    ax.annotate("", (0, 2.75), (0, 2.25), arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.text(0.08, 2.6, "$V$", fontsize=11)
    ax.set(xlim=(-lim, lim), ylim=(-lim, 2.75))
    ax.text(lim + 0.42, 0.0, "$U$", fontsize=11, va="center")
    bare(ax)
    save(fig, "sch_kruskal")


def sch_penrose():
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    w = np.linspace(-30, 30, 6001)
    for r in (2.2, 3, 4.5):
        k = np.sqrt(-product(r))
        for sg in (1, -1):
            ax.plot(*compact(-sg * k * np.exp(-w), sg * k * np.exp(w)), color=GREY, lw=0.9)
    for r in (1.0, 1.7):
        k = np.sqrt(product(r))
        for sg in (1, -1):
            ax.plot(*compact(sg * k * np.exp(-w), sg * k * np.exp(w)), color=GREY, lw=0.9)
    k = np.exp(np.linspace(-30, 30, 6001))
    for t in (-4, 0, 4):
        m = np.exp(t / 4)
        for sg in (1, -1):
            ax.plot(*compact(-sg * k / m, sg * k * m), color=RED, lw=0.9, ls="--")
            kk = k[k < 1]
            ax.plot(*compact(sg * kk / m, sg * kk * m), color=RED, lw=0.9, ls="--")
    h = PI / 2
    ax.plot([-h, h], [-h, h], color=BLUE, lw=1.8)
    ax.plot([-h, h], [h, -h], color=BLUE, lw=1.8)
    for sg in (1, -1):
        ax.plot([sg * h, sg * PI, sg * h], [h, 0, -h], color="k", lw=1.3)
        zigzag(ax, [-h, h], [sg * h, sg * h], amp=0.035, wavelength=0.15)
        ax.plot([sg * PI], [0], "ko", ms=3.5)
        for q in (1, -1):
            ax.plot([sg * h], [q * h], "ko", ms=3.5)
        ax.text(sg * (h + 0.06), h + 0.08, "$i^+$", ha="center", va="bottom")
        ax.text(sg * (h + 0.06), -h - 0.08, "$i^-$", ha="center", va="top")
        ax.text(sg * (PI + 0.2), 0, "$i^0$", ha="center", va="center")
        ax.text(sg * (0.75 * PI + 0.2), 0.25 * PI + 0.16, r"$\mathscr{I}^+$", ha="center", va="center")
        ax.text(sg * (0.75 * PI + 0.2), -0.25 * PI - 0.16, r"$\mathscr{I}^-$", ha="center", va="center")
    box = dict(facecolor="white", edgecolor="none", pad=0.8)
    arrow = dict(arrowstyle="->", color=GREEN, lw=1.2, ls=(0, (6, 2, 1.5, 2)), shrinkA=0, shrinkB=0)
    a, b = -0.62, 1.12                                   # an outgoing ray and an ingoing ray
    ax.annotate("", (h - a, h + a), (-h - 2 * a, -h), arrowprops=arrow)
    ax.annotate("", (2 * b - h, h), (b + h, b - h), arrowprops=arrow)
    ax.text(2.25, -0.24, "ingoing", color=GREEN, fontsize=8, rotation=-45, ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.text(1.46, -0.02, "outgoing", color=GREEN, fontsize=8, rotation=45, ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    for txt, p in (("I", (PI / 2 + 0.33, 0.22)), ("I$'$", (-PI / 2 - 0.33, 0.22)), ("II", (0.24, 0.98)), ("II$'$", (0.26, -0.98))):
        ax.text(*p, txt, fontsize=12, weight="bold", ha="center", va="center", bbox=box, zorder=9)
    ax.text(0, h + 0.1, "$r=0$", ha="center", va="bottom")
    ax.text(0, -h - 0.1, "$r=0$", ha="center", va="top")
    ax.text(0.72, 0.60, "$r=2M$", color=BLUE, rotation=45, ha="center", va="center", fontsize=9, bbox=box)
    ax.text(0.72, -0.60, "$r=2M$", color=BLUE, rotation=-45, ha="center", va="center", fontsize=9, bbox=box)
    bare(ax)
    save(fig, "sch_penrose")


def collapse_maps():
    """Collapse of a ball of dust that is marginally bound (E=1): the surface falls from rest at infinity.

    Inside, the metric is a^2(eta)[-d eta^2 + d chi^2 + chi^2 dOmega^2] with a = eta^2/c, eta < 0.
    Outside it is Schwarzschild. The labels of the null rays inside, U = eta - chi and W = eta + chi,
    are extended to the exterior along the rays that leave or reach the surface chi = chi_s.
    """
    chi_s = 1.0                                          # comoving radius (any value: it is a choice of units)
    # tau = eta^3/(3c), r_s = chi_s eta^2/c and r_s = (9 M tau^2/2)^(1/3) with M=1  =>  c = 2 chi_s^3
    c = 2 * chi_s**3
    def surface(eta):
        r = chi_s * eta**2 / c
        x = np.sqrt(r / 2)
        t = -(4 / 3 * x**3 + 4 * x) + 2 * np.log((x + 1) / np.abs(x - 1))
        u, v = t - rstar(r), t + rstar(r)
        sg = np.where(r > 2, -1.0, 1.0)
        return r, sg * np.exp(-u / 4), np.exp(v / 4)
    return chi_s, c, surface


def sch_collapse():
    chi_s, c, surface = collapse_maps()
    p = lambda x: np.arctan(x / 3.5)                     # compactification of the labels
    eta_h = -np.sqrt(2 * c / chi_s)                      # the surface crosses r = 2M
    label_h = eta_h - chi_s                              # label U of the event horizon
    eta = -np.concatenate([np.linspace(1e-3, 12, 6000), np.linspace(12.01, 400, 3000)])
    fig, ax = plt.subplots(figsize=(4.2, 5.0))
    X = lambda U, W: (p(W) - p(U), p(W) + p(U))
    xs, ys = X(eta - chi_s, eta + chi_s)
    ax.fill_betweenx(ys, 0, xs, color="#e9dcc0", lw=0)   # the star
    ax.fill_betweenx([0, ys[0]], [0, 0], [xs[0], xs[0]], color="#e9dcc0", lw=0)
    ax.plot(xs, ys, color=GOLD, lw=1.8)
    # black hole region: U > label_h
    Rmax = 2 * p(-label_h)
    ax.fill([0, Rmax, 0], [2 * p(label_h), 0, 0], color=BLUE, alpha=0.16, lw=0)
    ax.plot([0, Rmax], [2 * p(label_h), 0], color=BLUE, lw=1.8)
    zigzag(ax, [0, Rmax], [0, 0], amp=0.035, wavelength=0.15)
    ax.plot([0, 0], [-PI, 0], color="k", lw=1.0, ls=(0, (6, 2)))
    w = p(-label_h)
    ax.plot([0, w + PI / 2, Rmax], [-PI, w - PI / 2, 0], color="k", lw=1.3)
    for e0 in (-5.0, -3.4, -2.45):                       # light rays that leave the surface
        U, W0 = e0 - chi_s, e0 + chi_s
        a, b = X(U, W0), X(U, -label_h)
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color=RED, lw=1.0, ls="--", shrinkA=0, shrinkB=0))
    U = -1.0 - chi_s                                    # emitted after the crossing: ends at r=0
    a = X(U, -1.0 + chi_s)
    ax.annotate("", (-2 * p(U), 0), a, arrowprops=dict(arrowstyle="->", color=RED, lw=1.0, ls="--", shrinkA=0, shrinkB=0))
    for q in ((0, -PI), (w + PI / 2, w - PI / 2), (Rmax, 0)):
        ax.plot(*q, "ko", ms=3.5)
    ax.text(Rmax + 0.1, 0.05, "$i^+$"); ax.text(w + PI / 2 + 0.08, w - PI / 2, "$i^0$", va="center")
    ax.text(0.05, -PI - 0.08, "$i^-$", va="top")
    ax.text((Rmax + w + PI / 2) / 2 + 0.12, (w - PI / 2) / 2 + 0.08, r"$\mathscr{I}^+$")
    ax.text((w + PI / 2) / 2 + 0.12, (-PI + w - PI / 2) / 2 - 0.2, r"$\mathscr{I}^-$")
    ax.text(Rmax / 2, 0.09, "singularity $r=0$", ha="center", fontsize=9)
    ax.text(-0.12, -2.3, "$r=0$ (centre)", rotation=90, ha="center", va="center", fontsize=9)
    ax.text(0.16, -1.62, "star", fontsize=9.5, ha="center")
    ax.text(0.30, -2.0, "surface", fontsize=9, color="#8a5d0c")
    ax.annotate("event\nhorizon", (0, 2 * p(label_h)), (-0.32, 2 * p(label_h) + 0.25), fontsize=9, color=BLUE, va="center", ha="right",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.9))
    ax.text(0.27, -0.55, "black\nhole", fontsize=9, color=BLUE, ha="center", va="center")
    bare(ax)
    save(fig, "sch_collapse")


def t_infall(r, r0):
    """Schwarzschild time of the radial fall with E=1, with t=0 at r0."""
    F = lambda r: -(4 / 3 * (r / 2)**1.5 + 4 * np.sqrt(r / 2)) + 2 * np.log((np.sqrt(r / 2) + 1) / np.abs(np.sqrt(r / 2) - 1))
    return F(r) - F(r0)


def sch_infall():
    r0 = 6.0
    tau_sing = np.sqrt(2) / 3 * r0**1.5
    radius = lambda tau: (1.5 * np.sqrt(2) * (tau_sing - tau))**(2 / 3)
    def kruskal(r, t):
        a = np.sqrt(np.abs(r / 2 - 1)) * np.exp(r / 4)
        return np.where(r > 2, a * np.cosh(t / 4), a * np.sinh(t / 4)), np.where(r > 2, a * np.sinh(t / 4), a * np.cosh(t / 4))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 3.25), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.36))
    lim = 9.0
    ax.plot([-1.2, lim], [-1.2, lim], color=BLUE, lw=1.6)
    ax.plot([-1.2, 1.2], [1.2, -1.2], color=BLUE, lw=1.6)
    x = np.linspace(-1.5, 9, 540)
    y = np.sqrt(1 + x**2)
    ax.fill_between(x, y, lim, where=y < lim, color="0.9", lw=0)
    zigzag(ax, x, y, amp=0.08, wavelength=0.34)
    s = np.linspace(-0.4, 3, 300)
    k = np.sqrt(-product(r0))
    ax.plot(k * np.cosh(s), k * np.sinh(s), color=RED, lw=1.8)
    r = np.concatenate([np.linspace(r0, 2 + 1e-7, 3000), np.linspace(2 - 1e-7, 1e-6, 3000)])
    U, V = kruskal(r, t_infall(r, r0))
    ax.plot(U, V, color="k", lw=1.8)
    taus = 0.5 * np.arange(14)
    for tau in taus:                                     # signals: û = V - U = const
        re = radius(tau)
        Ue, Ve = (float(q) for q in kruskal(re, t_infall(re, r0)))
        uh = Ve - Ue
        if re > 2:
            vh = k**2 / (-uh)                            # arrival at r = r0
        else:
            vh = 1 / uh                                  # arrival at r = 0
        Ua, Va = (vh - uh) / 2, (vh + uh) / 2
        end = min(Ua, 20)
        ax.plot([Ue, end], [Ve, Ve + end - Ue], color=GREEN, lw=0.8)
        ax.plot(Ue, Ve, "o", color="k", ms=2.6, zorder=5)
        if re > 2 and Ua < lim:
            ax.plot(Ua, Va, "o", color=RED, ms=2.8, zorder=5)
    ax.set(xlim=(-1.2, lim), ylim=(-1.2, lim))
    box = dict(facecolor="white", edgecolor="none", pad=0.6)
    ax.text(6.75, 0.45, "observer\n$r=6M$", color=RED, fontsize=8, va="center")
    ax.annotate("emitter", (5.75, 1.05), (3.0, 0.45), fontsize=8.5, arrowprops=dict(arrowstyle="-", lw=0.7), va="center")
    ax.text(1.4, 6.4, "$r=0$", fontsize=9)
    ax.text(1.35, -0.95, "$r=2M$", color=BLUE, fontsize=8.5)
    ax.set_aspect("equal")
    ax.set(xlabel="$U$", ylabel="$V$", xticks=[0, 3, 6, 9], yticks=[0, 3, 6, 9])
    ax.set_title("(a)", loc="left", fontsize=10)
    # (b) redshift against the arrival time
    re = 2 + np.concatenate([np.geomspace(1e-5, 1e-2, 200), np.linspace(1.01e-2, 4, 800)])
    u = t_infall(re, r0) - rstar(re)
    ta = u + rstar(r0)
    fo = 1 - 2 / r0
    z1 = np.sqrt(fo) / (1 - np.sqrt(2 / re))
    bx.semilogy(ta, z1, color="k", lw=1.5)
    amp = z1[0] * np.exp(-ta[0] / 4)
    bx.semilogy(ta, amp * np.exp(ta / 4), color=GREY, lw=1.0, ls="--")
    rr = radius(taus); rr = rr[rr > 2]
    bx.semilogy(t_infall(rr, r0) - rstar(rr) + rstar(r0), np.sqrt(fo) / (1 - np.sqrt(2 / rr)), "o", color=GREEN, ms=4)
    bx.text(15.6, 1.3, r"$\propto \mathrm{e}^{t/4M}$", color="0.35", fontsize=10)
    bx.set(xlim=(-1, 30), ylim=(0.8, 120), xlabel=r"arrival time $t/M$", ylabel=r"redshift factor $1+z$")
    bx.set_title("(b)", loc="left", fontsize=10)
    save(fig, "sch_infall")


def sch_potential():
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    r = np.linspace(2, 30, 3000)
    W = lambda r, L: (1 - 2 / r) * (1 + L**2 / r**2)
    for L, col, lab in ((3.0, GREY, "3"), (np.sqrt(12), GREEN, r"\sqrt{12}"), (4.0, BLUE, "4"), (4.5, RED, "4.5")):
        ax.plot(r, W(r, L), color=col)
        if L >= np.sqrt(12):
            disc = np.sqrt(max(L**4 - 12 * L**2, 0))
            rs, ru = (L**2 + disc) / 2, (L**2 - disc) / 2
            ax.plot(rs, W(rs, L), "o", color=col, ms=5)
            if disc > 1e-6:
                ax.plot(ru, W(ru, L), "o", mfc="white", color=col, ms=5)
    ax.axhline(1, color="k", lw=0.7, ls=":")
    ax.text(4.9, 1.115, "$L=4.5M$", color=RED, fontsize=9)
    ax.text(5.3, 1.012, "$L=4M$", color=BLUE, fontsize=9)
    ax.text(6.1, 0.815, "$L=3M$", color="0.35", fontsize=9)
    ax.text(29.8, 1.006, "$E=1$", fontsize=9, ha="right")
    ax.annotate(r"$L=\sqrt{12}\,M$: ISCO, $r=6M$", (6, 8 / 9), (10.5, 0.85), fontsize=9, color=GREEN, arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.8), va="center")
    ax.set(xlim=(2, 30), ylim=(0.8, 1.17), xlabel="$r/M$", ylabel=r"$W(r)=f\,(1+L^2/r^2)$")
    save(fig, "sch_potential")


def sch_orbits():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 2.95), gridspec_kw=dict(wspace=0.08))
    # (a) bound orbit with semi-latus rectum p and eccentricity e: u = (1 + e cos chi)/p
    p, e = 20.0, 0.6
    L = np.sqrt(p**2 / (p - 3 - e**2))
    n = 3
    s = solve_ivp(lambda ph, y: [y[1], 1 / L**2 - y[0] + 3 * y[0]**2], [0, 2 * PI * n * 1.35], [(1 + e) / p, 0],
                  rtol=1e-10, atol=1e-12, dense_output=True, events=lambda ph, y: y[1])
    turn = s.t_events[0]; peri = [q for q in turn if s.sol(q)[0] > 1 / p and q > 1e-6][:n]
    ph = np.linspace(0, peri[-1], 4000)
    u = s.sol(ph)[0]
    ax.plot(np.cos(ph) / u, np.sin(ph) / u, color=BLUE, lw=1.3)
    for q in [0] + peri:
        ax.plot([0, np.cos(q) * p / (1 + e)], [0, np.sin(q) * p / (1 + e)], color=RED, lw=0.8, ls="--")
        ax.plot(np.cos(q) * p / (1 + e), np.sin(q) * p / (1 + e), "o", color=RED, ms=4)
    print("precession per orbit [deg]", np.degrees(peri[0] - 2 * PI), "leading", np.degrees(6 * PI / p),
          "E", np.sqrt(((p - 2)**2 - 4 * e**2) / (p * (p - 3 - e**2))), "L", L)
    ax.add_patch(plt.Circle((0, 0), 2, color="k"))
    ax.set(xlim=(-52, 52), ylim=(-54, 42)); bare(ax)
    ax.set_title("(a)", loc="left", fontsize=10)
    # (b) light rays
    bc = 3 * np.sqrt(3)
    bx.add_patch(plt.Circle((0, 0), 2, color="k"))
    bx.add_patch(plt.Circle((0, 0), 3, fill=False, color="k", lw=0.9, ls=":"))
    X0 = 60.0
    for b in (2.5, 4.0, 5.0, 5.19, 5.205, 5.5, 6.5, 8.0, 10.0):
        r0 = np.hypot(X0, b); ph0 = np.arctan2(b, X0)
        up = np.sqrt(1 / b**2 - (1 - 2 / r0) / r0**2)
        hit = lambda ph, y: y[0] - 0.5; hit.terminal = True
        out = lambda ph, y: y[0] - 1 / 60.0; out.terminal = True; out.direction = -1
        s = solve_ivp(lambda ph, y: [y[1], 3 * y[0]**2 - y[0]], [ph0, ph0 + 20], [1 / r0, up], rtol=1e-11, atol=1e-13, events=[hit, out], max_step=0.01)
        captured = len(s.t_events[0]) > 0
        x, y = np.cos(s.t) / s.y[0], np.sin(s.t) / s.y[0]
        bx.plot(x, y, color=RED if captured else BLUE, lw=1.0, ls="-" if not captured else (0, (5, 1.5)))
        assert captured == (b < bc)
    bx.text(3.4, -3.9, "$3M$", fontsize=9)
    bx.annotate("", (2.12, -2.12), (3.4, -3.4), arrowprops=dict(arrowstyle="-", lw=0.7))
    bx.set(xlim=(-12, 14), ylim=(-12.5, 11.5)); bare(bx)
    bx.set_title("(b)", loc="left", fontsize=10)
    save(fig, "sch_orbits")


# ---- Reissner-Nordstrom -----------------------------------------------------------
def rn_f():
    fig, ax = plt.subplots(figsize=(5.0, 3.1))
    r = np.linspace(0.05, 6, 3000)
    for Q, col, sty in ((0.0, GREY, "--"), (0.9, BLUE, "-"), (1.0, GREEN, "-"), (1.1, RED, "-")):
        ax.plot(r, 1 - 2 / r + Q**2 / r**2, color=col, ls=sty)
    ax.axhline(0, color="k", lw=0.7)
    w = np.sqrt(1 - 0.81)
    ax.plot([1 - w, 1 + w], [0, 0], "o", color=BLUE, ms=4.5, zorder=5)
    ax.plot([1], [0], "o", color=GREEN, ms=4.5, zorder=5)
    ax.text(1 - w - 0.07, -0.12, "$r_-$", color=BLUE, ha="right", fontsize=10)
    ax.text(1 + w + 0.05, -0.16, "$r_+$", color=BLUE, fontsize=10)
    ax.annotate("$Q=1.1M$: no horizon", (1.21, 0.19), (2.0, 0.98), color=RED, fontsize=9, arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
    ax.annotate("$Q=M$: double root", (0.72, 0.151), (1.15, 1.32), color=GREEN, fontsize=9, arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.7))
    ax.text(0.92, -0.36, "$Q=0.9M$", color=BLUE, fontsize=9, ha="center")
    ax.text(1.75, -0.36, "$Q=0$ (Schwarzschild)", color="0.35", fontsize=9)
    ax.set(xlim=(0, 6), ylim=(-0.6, 1.5), xlabel="$r/M$", ylabel=r"$f(r)=\Delta/r^2$")
    save(fig, "rn_f")


class RN:                                                # functions of a hole with Q < M
    def __init__(self, Q):
        w = np.sqrt(1 - Q**2)
        self.Q, self.rp, self.rm = Q, 1 + w, 1 - w
        self.kp, self.km = w / self.rp**2, w / self.rm**2

    def f(self, r):
        return (r - self.rp) * (r - self.rm) / r**2

    def rstar(self, r):
        return r + np.log(np.abs(r / self.rp - 1)) / (2 * self.kp) - np.log(np.abs(r / self.rm - 1)) / (2 * self.km)


def block_maps(k):
    """Compact null coordinates in each block of the tower: functions of (u, v)."""
    a = lambda x: np.arctan(np.exp(np.clip(x, -300, 300)))
    return {
        "I": lambda u, v: (-a(-k * u), a(k * v)),
        "I'": lambda u, v: (a(-k * u), -a(k * v)),
        "II": lambda u, v: (a(-k * u), a(k * v)),
        "III": lambda u, v: (a(-k * u), PI - a(k * v)),        # right-hand region III
        "III'": lambda u, v: (PI - a(-k * u), a(k * v)),       # left-hand region III
        "II'": lambda u, v: (PI - a(-k * u), PI - a(k * v)),
    }


def rn_tower():
    bh = RN(0.95)
    k = bh.kp
    maps = block_maps(k)
    fig, ax = plt.subplots(figsize=(4.5, 6.9))
    s = np.concatenate([-np.geomspace(1e-3, 400, 1500)[::-1], np.geomspace(1e-3, 400, 1500)])
    def draw(block, r=None, t=None, shift=0.0, **kw):
        if r is not None:
            tt, rs = s, bh.rstar(r) * np.ones_like(s)
        else:
            tt = t * np.ones_like(s)
            rs = s if block != "III" and block != "III'" else np.geomspace(1e-6, 400, 3000)
            tt = t * np.ones_like(rs)
        a, b = maps[block](tt - rs, tt + rs)
        ax.plot(b - a, b + a + shift, **kw)
    rk = dict(color=GREY, lw=0.85)
    tk = dict(color=RED, lw=0.85, ls="--")
    h = PI / 2
    for sh in (0.0, 2 * PI):
        for b in ("I", "I'"):
            for r in (1.36, 2.0, 5.0): draw(b, r=r, shift=sh, **rk)
            for t in (-8, 0, 8): draw(b, t=t, shift=sh, **tk)
        for r in (0.72, 0.95, 1.22):
            draw("II", r=r, shift=sh, **rk)
            draw("II'", r=r, shift=sh - 2 * PI, **rk)
        for t in (-6, 0, 6):
            draw("II", t=t, shift=sh, **tk)
            draw("II'", t=t, shift=sh - 2 * PI, **tk)
    for b in ("III", "III'"):
        for r in (0.65, 0.684): draw(b, r=r, **rk)
        for t in (-5, 0, 5): draw(b, t=t, **tk)
    for T0 in (0, 2 * PI):
        for sg in (1, -1):
            ax.plot([sg * h, sg * PI, sg * h], [T0 + h, T0, T0 - h], color="k", lw=1.3)       # scri
            ax.plot([-sg * h, sg * h], [T0 - h, T0 + h], color=BLUE, lw=1.7)                   # r = r_+
            ax.plot(sg * PI, T0, "ko", ms=3.2)
            ax.text(sg * (PI + 0.3), T0, "$i^0$", ha="center", va="center", fontsize=9)
            ax.text(sg * (h + 0.33), T0 + h + 0.03, "$i^+$", ha="center", va="bottom", fontsize=9)
            ax.text(sg * (h + 0.33), T0 - h - 0.03, "$i^-$", ha="center", va="top", fontsize=9)
            ax.text(sg * (0.75 * PI + 0.24), T0 + 0.25 * PI + 0.2, r"$\mathscr{I}^+$", ha="center", va="center", fontsize=9)
            ax.text(sg * (0.75 * PI + 0.24), T0 - 0.25 * PI - 0.2, r"$\mathscr{I}^-$", ha="center", va="center", fontsize=9)
    for sg in (1, -1):
        ax.plot([-sg * h, sg * h], [PI - h, PI + h], color=GREEN, lw=1.7, ls=(0, (7, 1.5)))    # r = r_-
        zigzag(ax, [sg * h, sg * h], [h, 3 * h], amp=0.045, wavelength=0.18)
        ax.plot([sg * h, 0], [-h, -PI], color=GREEN, lw=1.7, ls=(0, (7, 1.5)))
        ax.plot([sg * h, 0], [2 * PI + h, 3 * PI], color=GREEN, lw=1.7, ls=(0, (7, 1.5)))
        zigzag(ax, [sg * h, sg * h], [-h, -h - 0.75], amp=0.045, wavelength=0.18)
        zigzag(ax, [sg * h, sg * h], [2 * PI + h, 2 * PI + h + 0.75], amp=0.045, wavelength=0.18)
    # radial geodesic of a neutral particle, E = 1
    E = 1.0
    root = lambda r: np.sqrt(np.maximum(E**2 - bh.f(r), 0))
    rmin = bh.Q**2 / 2
    d = np.geomspace(1e-60, 1, 4001)                            # distances to a horizon, down to 1e-60
    # r is stored together with its exact distance to the nearest horizon, needed by the logarithm of r_*
    seg = [(bh.rp, +d[::-1] * 60.0, "I"), (bh.rp, -d * (bh.rp - 1), "II"), (bh.rm, +d[::-1] * (1 - bh.rm), "II"), (bh.rm, -d * (bh.rm - rmin), "III'")]
    r_in = np.concatenate([a + x for a, x, _ in seg])
    dist = np.concatenate([x for _, x, _ in seg]); near = np.concatenate([np.full(len(x), a) for a, x, _ in seg])
    tag = np.concatenate([[c] * len(x) for _, x, c in seg])
    lp = np.where(near == bh.rp, np.log(np.abs(dist / bh.rp)), np.log(np.abs(r_in / bh.rp - 1) + (near == bh.rp)))
    lm = np.where(near == bh.rm, np.log(np.abs(dist / bh.rm)), np.log(np.abs(r_in / bh.rm - 1) + (near == bh.rm)))
    rst = r_in + lp / (2 * bh.kp) - lm / (2 * bh.km)
    # along the ingoing part dv/dr = -1/[R(E + R)] with R = |dr/dtau|: finite at the horizons; the turning point is an integrable singularity: use r = rmin + w^2
    w = np.sqrt(np.maximum(r_in - rmin, 0))
    dvdw = -2 / (np.sqrt(np.maximum((E**2 - bh.f(r_in)) / np.maximum(w**2, 1e-30), 1e-30)) * (E + root(r_in)))
    dvdw[-1] = dvdw[-2]
    v = np.concatenate([[0], np.cumsum(0.5 * (dvdw[1:] + dvdw[:-1]) * np.diff(w))])
    v -= np.interp(-bh.rp, -r_in, v) + 1.5                      # choice of the origin of t: v = -1.5 at r_+
    u = v - 2 * rst
    line = dict(color=GOLD, lw=2.0, zorder=6)
    pts = []
    for b in ("I", "II", "III'"):
        m = tag == b
        a, c = maps[b](u[m], v[m]); pts.append((c - a, c + a))
    # outgoing part: u finite; by time symmetry about the turning point u_out - u_t = v_t - v
    ut, vt = u[-1], v[-1]
    u_out = ut + (vt - v)
    v_out = u_out + 2 * rst
    for c, b in (("III'", "III'"), ("II", "II'"), ("I", "Inext")):
        m = tag == c
        if b == "Inext":
            aa = PI - np.arctan(np.exp(np.clip(-k * u_out[m], -300, 300)))
            cc = PI + np.arctan(np.exp(np.clip(k * v_out[m], -300, 300)))
        else:
            aa, cc = maps[b](u_out[m], v_out[m])
        pts.append(((cc - aa)[::-1], (cc + aa)[::-1]))
    px, py = np.concatenate([q[0] for q in pts]), np.concatenate([q[1] for q in pts])
    print("largest jump of the worldline in the tower", np.max(np.hypot(np.diff(px), np.diff(py))), "monotonic", np.all(np.diff(py) > -1e-6))
    ax.plot(px, py, **line)
    i = len(px) - 1
    j = np.where(np.hypot(px - px[i], py - py[i]) > 0.15)[0][-1]
    ax.annotate("", (px[i], py[i]), (px[j], py[j]), arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2), zorder=7)
    box = dict(facecolor="white", edgecolor="none", pad=0.7)
    for txt, q in (("I", (h + 0.42, -0.36)), ("I$'$", (-h - 0.42, -0.36)), ("II", (-0.36, h - 0.42)), ("III$'$", (-0.85, PI)), ("III", (0.88, PI)),
                   ("II$'$", (-0.36, 3 * h + 0.42)), ("I", (h + 0.62, 2 * PI - 0.42)), ("I$'$", (-h - 0.42, 2 * PI - 0.36)), ("II", (0.28, 5 * h - 0.42)), ("II$'$", (0.30, -h + 0.40))):
        ax.text(*q, txt, fontsize=11, weight="bold", ha="center", va="center", bbox=box, zorder=9)
    ax.text(-0.8, 0.8, "$r_+$", color=BLUE, fontsize=10, ha="center", va="center", bbox=box, zorder=9)
    ax.text(0.80, h + 0.78, "$r_-$", color=GREEN, fontsize=10, ha="center", va="center", bbox=box, zorder=9)
    ax.text(h + 0.24, PI, "$r=0$", rotation=90, ha="center", va="center", fontsize=9.5)
    ax.text(-h - 0.24, PI, "$r=0$", rotation=90, ha="center", va="center", fontsize=9.5)
    for y in (-PI - 0.02, 3 * PI + 0.02):
        ax.text(0, y - 0.12 if y < 0 else y + 0.1, r"$\vdots$", ha="center", va="top" if y < 0 else "bottom", fontsize=13)
    ax.set(xlim=(-PI - 0.4, PI + 0.4), ylim=(-PI - 0.6, 3 * PI + 0.6))
    bare(ax)
    save(fig, "rn_tower")


def rn_extremal():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.6, 5.4), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.12))
    s = np.concatenate([-np.geomspace(1e-3, 4000, 1500)[::-1], np.geomspace(1e-3, 4000, 1500)])
    rk = dict(color=GREY, lw=0.85); tk = dict(color=RED, lw=0.85, ls="--")
    at = lambda x: np.arctan(x / 4)
    rs = lambda r: r + 2 * np.log(np.abs(r - 1)) - 1 / (r - 1) - 1      # r_*(0) = 0
    h = PI / 2
    for sh in (0, 2 * PI):
        for r in (1.35, 2.2, 4.5):
            a, b = at(s - rs(r)), at(s + rs(r)); ax.plot(b - a, b + a + sh, **rk)
        for t in (-7, 0, 7):
            a, b = at(t - s), at(t + s); ax.plot(b - a, b + a + sh, **tk)
        for r in (0.72, 0.87):
            a, b = PI + at(s - rs(r)), at(s + rs(r)); ax.plot(b - a, b + a + sh, **rk)
        x = np.geomspace(1e-5, 4000, 2000)
        for t in (-7, 0, 7):
            a, b = PI + at(t - x), at(t + x); ax.plot(b - a, b + a + sh, **tk)
        ax.plot([0, PI, 0], [sh + PI, sh, sh - PI], color="k", lw=1.3)
        ax.plot([-PI, 0], [sh, sh + PI], color=BLUE, lw=1.7)
        ax.plot([-PI, 0], [sh, sh - PI], color=BLUE, lw=1.7)
        ax.plot([-PI, 0], [sh + 2 * PI, sh + PI], color=BLUE, lw=1.7)
        ax.plot(PI, sh, "ko", ms=3.2)
        ax.text(PI + 0.42, sh, "$i^0$", ha="center", va="center", fontsize=9)
        ax.text(h + 0.38, sh + h + 0.3, r"$\mathscr{I}^+$", ha="center", va="center", fontsize=9)
        ax.text(h + 0.38, sh - h - 0.3, r"$\mathscr{I}^-$", ha="center", va="center", fontsize=9)
        box = dict(facecolor="white", edgecolor="none", pad=0.7)
        ax.text(0.95, sh + 0.45, "I", fontsize=11, weight="bold", ha="center", va="center", bbox=box, zorder=9)
        ax.text(-2.25, sh + PI + 0.38, "III", fontsize=11, weight="bold", ha="center", va="center", bbox=box, zorder=9)
        ax.text(-1.45, sh + 1.7, "$r=M$", color=BLUE, fontsize=9.5, rotation=45, ha="center", va="center", bbox=box, zorder=9)
    zigzag(ax, [-PI, -PI], [-1.6, 4 * PI + 0.0], amp=0.06, wavelength=0.27)
    ax.text(-PI - 0.32, PI, "$r=0$", rotation=90, ha="center", va="center", fontsize=9.5)
    for y in (-PI - 0.25, 4 * PI + 0.2):
        ax.text(-h, y, r"$\vdots$", ha="center", va="top" if y < 0 else "bottom", fontsize=13)
    ax.set(xlim=(-PI - 0.6, PI + 0.6), ylim=(-PI - 1.0, 4 * PI + 1.0)); bare(ax)
    ax.set_title("(a) $Q^2=M^2$", fontsize=10)
    # naked singularity
    Q = 1.1; W = np.sqrt(Q**2 - 1)
    g = lambda r: r + np.log(r**2 - 2 * r + Q**2) + (2 - Q**2) / W * np.arctan((r - 1) / W)
    rs = lambda r: g(r) - g(0.0)
    for r in (1.0, 1.5, 3.0, 7.0):
        a, b = at(s - rs(r)), at(s + rs(r)); bx.plot(b - a, b + a, **rk)
    x = np.geomspace(1e-5, 4000, 2000)
    for t in (-7, 0, 7):
        a, b = at(t - x), at(t + x); bx.plot(b - a, b + a, **tk)
    bx.plot([0, PI, 0], [PI, 0, -PI], color="k", lw=1.3)
    zigzag(bx, [0, 0], [-PI, PI], amp=0.05, wavelength=0.22)
    for q, txt, off in (((0, PI), "$i^+$", (0.0, 0.3)), ((0, -PI), "$i^-$", (0.0, -0.3)), ((PI, 0), "$i^0$", (0.28, 0))):
        bx.plot(*q, "ko", ms=3.5); bx.text(q[0] + off[0], q[1] + off[1], txt, ha="center", va="center", fontsize=9)
    bx.text(h + 0.3, h + 0.3, r"$\mathscr{I}^+$", ha="center", va="center", fontsize=9)
    bx.text(h + 0.3, -h - 0.3, r"$\mathscr{I}^-$", ha="center", va="center", fontsize=9)
    bx.text(-0.32, 0, "$r=0$", rotation=90, ha="center", va="center", fontsize=9.5)
    bx.set(xlim=(-0.6, PI + 0.6), ylim=(-PI - 0.6, PI + 0.6)); bare(bx)
    bx.set_title("(b) $Q^2>M^2$", fontsize=10)
    save(fig, "rn_extremal")


def rn_trajectories():
    Q, r0, gam, L = 0.95, 10.0, 1.2, 3.0
    bh = RN(Q)
    fp = lambda r: 2 / r**2 - 2 * Q**2 / r**3
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.08))
    for q, col, name in ((Q, GREEN, "q=+Q"), (0.0, BLUE, "q=0"), (-Q, RED, "q=-Q")):
        qQ = q * Q
        E = gam * np.sqrt(bh.f(r0)) + qQ / r0
        R = lambda r: (E - qQ / r)**2 - bh.f(r) * (1 + L**2 / r**2)
        dR = lambda r: 2 * (E - qQ / r) * qQ / r**2 - fp(r) * (1 + L**2 / r**2) + 2 * bh.f(r) * L**2 / r**3
        out = lambda t, y: y[0] - 40; out.terminal = True; out.direction = 1
        s = solve_ivp(lambda t, y: [y[1], dR(y[0]) / 2, L / y[0]**2], [0, 400], [r0, -np.sqrt(R(r0)), 0.0],
                      rtol=1e-11, atol=1e-12, events=out, max_step=0.05)
        err = np.max(np.abs(s.y[1]**2 - R(s.y[0])))
        r, ph = s.y[0], s.y[2] + 0.12
        i = np.argmin(r)
        esc = np.where((np.arange(len(r)) > i) & (r > bh.rp))[0][0]
        print(name, "E = %.4f" % E, "r_min = %.3f" % r[i], "angle = %.3f pi" % ((ph[-1] - ph[0]) / PI), "constraint error %.1e" % err)
        x, y = r * np.cos(ph), r * np.sin(ph)
        for a in (ax, bx):
            if r[i] < bh.rm:
                a.plot(x[:esc + 1], y[:esc + 1], color=col, lw=1.4)
                a.plot(x[esc:], y[esc:], color=col, lw=1.4, ls=(0, (4, 1.6)))
            else:
                a.plot(x, y, color=col, lw=1.4)
    ax.plot(r0 * np.cos(0.12), r0 * np.sin(0.12), "ko", ms=4)
    for a in (ax, bx):
        a.add_patch(plt.Circle((0, 0), bh.rp, fill=False, color="k", lw=1.3))
        a.add_patch(plt.Circle((0, 0), bh.rm, fill=False, color="k", lw=1.0, ls=":"))
    ax.set(xlim=(-10, 11), ylim=(-9, 9)); bare(ax)
    bx.plot(0, 0, "k*", ms=5)
    bx.set(xlim=(-1.9, 1.9), ylim=(-2.1, 2.1)); bare(bx)
    ax.set_title("(a)", loc="left", fontsize=10); bx.set_title("(b)", loc="left", fontsize=10)
    box = dict(facecolor="white", edgecolor="none", pad=0.6)
    ax.text(-3.6, 3.9, "$q=+Q/M$", color=GREEN, fontsize=9, ha="right")
    ax.text(-4.6, -5.2, "$q=0$", color=BLUE, fontsize=9)
    ax.text(5.6, 6.2, "$q=-Q/M$", color=RED, fontsize=9)
    ax.text(10.1, 1.9, "start", fontsize=8.5, ha="center")
    bx.text(1.02, -1.28, "$r_+$", fontsize=10, bbox=box)
    bx.text(-0.02, 0.27, "$r_-$", fontsize=9.5, ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.2))
    save(fig, "rn_trajectories")


if __name__ == "__main__":
    names = sys.argv[1:] or ["sch_ef", "sch_kruskal", "sch_penrose", "sch_collapse", "sch_infall", "sch_potential", "sch_orbits",
                             "rn_f", "rn_tower", "rn_extremal", "rn_trajectories"]
    for name in names:
        globals()[name]()
        print("done", name)
