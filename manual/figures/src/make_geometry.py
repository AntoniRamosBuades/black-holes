"""Figures of chapters 1 (geodesics) and 2 (Penrose diagrams).  Run: python make_geometry.py"""
import numpy as np
from scipy.special import ellipe
from figstyle import plt, save, BLUE, RED, GREY, GREEN, GOLD

PI = np.pi
WHITE = dict(boxstyle="round,pad=0.12", fc="white", ec="none")


def clean(ax):
    ax.set_aspect("equal")
    ax.axis("off")


def arrow(ax, start, end, color="k", lw=1.0, **kw):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


# ----------------------------------------------------------------------------- chapter 1
def light_cone():
    """Light cone of an event O in 2+1 dimensions, seen from a point slightly above the horizontal."""
    tilt = np.radians(18)

    def proj(x, y, t):                       # orthographic projection
        return np.asarray(x), np.asarray(t)*np.cos(tilt) + np.asarray(y)*np.sin(tilt)

    phi = np.linspace(0, 2*PI, 400)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for s in (1, -1):
        cx, cy = proj(np.cos(phi), np.sin(phi), s*np.ones_like(phi))
        ax.fill(cx, cy, color=GOLD, alpha=0.22, lw=0)
        ax.plot(cx, cy, color=GOLD, lw=1.2)
        # generators that form the outline: tangents from the origin to the projected ellipse
        k = np.tan(tilt)
        for sg in (1, -1):
            p = np.arcsin(np.clip(-s*k, -1, 1))
            p = p if sg == 1 else PI - p
            ex, ey = proj(np.cos(p), np.sin(p), s)
            ax.plot([0, ex], [0, ey], color=GOLD, lw=1.6)
        px, py = proj(np.cos(phi), np.sin(phi), s*np.ones_like(phi))
        ax.fill(np.append(px[np.sin(phi)*s <= 1], 0), np.append(py[np.sin(phi)*s <= 1], 0),
                color=GOLD, alpha=0.10, lw=0)
    sx, sy = [-1.75, 1.35, 1.75, -1.35], [-1.0, -1.0, 1.0, 1.0]
    gx, gy = proj(sx, sy, np.zeros(4))
    ax.fill(gx, gy, color=GREY, alpha=0.16, lw=0)
    ax.text(*proj(-1.10, -0.72, 0), "$t=0$", color="k", ha="center", va="center", fontsize=9)
    # a massive particle through O
    t = np.linspace(-1.12, 1.12, 200)
    wx, wy = proj(0.28*np.sin(1.3*t), 0*t, t)
    ax.plot(wx, wy, color=BLUE, lw=2)
    ax.text(wx[-1], wy[-1] + 0.24, "world line of a massive particle", color=BLUE, ha="center",
            va="bottom", fontsize=9)
    ax.plot(0, 0, "ko", ms=5)
    ax.text(0.10, -0.015, "$O$", va="center")
    for x, y, t0, name, col in ((-0.25, 0, 0.72, "$P$", BLUE), (0.78, 0, 0.78, "$N$", GOLD), (1.25, 0, 0.18, "$S$", RED)):
        qx, qy = proj(x, y, t0)
        ax.plot(qx, qy, "o", color=col, ms=5)
        ax.text(qx + 0.07, qy - 0.01, name, va="center", color="k")
    ax.text(1.25, 1.12, "future light cone of $O$", fontsize=9, ha="left", va="center")
    ax.text(1.25, -1.12, "past light cone of $O$", fontsize=9, ha="left", va="center")
    ax.text(-3.25, 0.98, "$P$: timelike separated\n$N$: null separated\n$S$: spacelike separated", fontsize=9, va="center")
    arrow(ax, (-2.6, -1.15), (-2.6, -0.45))
    ax.text(-2.52, -0.55, "$t$")
    ax.set_xlim(-3.3, 2.75)
    ax.set_ylim(-1.38, 1.62)
    clean(ax)
    save(fig, "geo_light_cone")


def signals(v=0.4, d=1.0):
    """Particles A, C, D at rest and B moving with speed v; light emitted by C and D at t0 = d/v."""
    t0 = d/v
    tBD, tA, tBC = t0 + d/(1 + v), t0 + d, t0 + d/(1 - v)
    tend = 5.4
    fig, ax = plt.subplots(figsize=(5.0, 4.5))
    for x, name in ((0, "C"), (d, "A"), (2*d, "D")):
        ax.plot([x, x], [0, tend], color=BLUE, lw=1.4)
        ax.text(x, tend + 0.08, rf"$\gamma_{name}$", color=BLUE, ha="center", va="bottom")
        ax.text(x, -0.13, name, ha="center", va="top")
        ax.plot([x, x], [-0.05, 0.05], color="k", lw=1)
    tb = 5.75
    ax.plot([0, v*tb], [0, tb], color="k", lw=2.2)
    ax.text(v*tb + 0.06, tb, r"$\gamma_B$", va="center")
    s = np.array([-0.55, 2.45])
    ax.plot(s, t0 + s, color=RED, lw=1.3)
    ax.plot(2*d - s, t0 + s, color=RED, lw=1.3, ls=(0, (6, 2)))
    ax.plot([0, -0.5], [t0, t0 + 0.5], color=RED, lw=1.3)
    ax.plot([2*d, 2*d + 0.5], [t0, t0 + 0.5], color=RED, lw=1.3, ls=(0, (6, 2)))
    ax.text(2.50, t0 + 2.45, "from $C$", color=RED, fontsize=9, va="center")
    ax.text(-0.62, t0 + 2.45, "from $D$", color=RED, fontsize=9, va="center", ha="right")
    x0 = -1.7
    for t, lab, x in ((t0, r"$t_0$", 2*d), (tBD, r"$t_{BD}$", v*tBD), (tA, r"$t_{AC}=t_{AD}$", d), (tBC, r"$t_{BC}$", v*tBC)):
        ax.plot([x0, x], [t, t], color=GREY, lw=0.8, ls=":")
        ax.text(x0 - 0.06, t, lab, ha="right", va="center", fontsize=9.5)
        ax.plot([x0 - 0.03, x0 + 0.03], [t, t], color="k", lw=1)
    ax.plot([d, v*tBD, v*tBC], [tA, tBD, tBC], "o", color=RED, ms=5, zorder=5)
    ax.plot([0, 2*d], [t0, t0], "s", color="k", ms=4.5, zorder=5)
    ax.plot(0, 0, "ko", ms=4.5)
    arrow(ax, (x0, 0), (x0, 5.9))
    arrow(ax, (x0, 0), (3.0, 0))
    ax.text(x0 + 0.08, 5.8, "$t$", va="center")
    ax.text(3.04, 0, "$x$", va="center")
    ax.set_xlim(-2.6, 3.15)
    ax.set_ylim(-0.4, 6.0)
    clean(ax)
    save(fig, "geo_signals")


def proper_time():
    """x = (alpha T/pi) sin(pi t/T): world lines and proper time (2/pi) E(alpha^2)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.0, 2.9), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.35))
    t = np.linspace(0, 1, 400)
    vals = [0.0, 0.5, 0.9]
    cols, ls = [BLUE, GREEN, RED], ["-", "--", "-."]
    for al, c, l in zip(vals, cols, ls):
        a.plot(al/PI*np.sin(PI*t), t, color=c, ls=l)
    z = np.array([[0, 0], [0.5, 0.5], [0, 1]])
    a.plot(z[:, 0], z[:, 1], color=GOLD, lw=1.1)
    a.text(0.42, 0.72, "light", color=GOLD, rotation=0, fontsize=9)
    a.plot([0, 0], [0, 1], "ko", ms=4)
    a.set(xlabel="$x/T$", ylabel="$t/T$", xlim=(-0.08, 0.62), ylim=(-0.03, 1.03))
    al = np.linspace(0, 1, 200)
    b.plot(al, 2/PI*ellipe(al**2), color="k")
    for x, c, m in zip(vals, cols, "osD"):
        b.plot(x, 2/PI*ellipe(x**2), m, color=c, ms=6, zorder=5, clip_on=False)
    b.annotate("geodesic", (0, 1), (0.10, 0.93), color=BLUE, fontsize=9, va="top",
               arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    b.text(0.53, 2/PI*ellipe(0.25) + 0.012, r"$\alpha=0.5$", color=GREEN, fontsize=9)
    b.text(0.86, 2/PI*ellipe(0.81) - 0.012, r"$\alpha=0.9$", color=RED, fontsize=9, ha="right", va="top")
    b.set(xlabel=r"maximum speed $\alpha$", ylabel=r"proper time $\tau/T$", xlim=(0, 1), ylim=(0.6, 1.02))
    save(fig, "geo_proper_time")


def killing_fields():
    """Killing fields of flat spacetime: time translation, rotation and boost, with their orbits."""
    fig, axs = plt.subplots(1, 3, figsize=(6.2, 2.35), gridspec_kw=dict(wspace=0.22))
    g = np.linspace(-0.8, 0.8, 5)
    X, Y = np.meshgrid(g, g)
    kw = dict(color=BLUE, angles="xy", scale_units="xy", width=0.011, headwidth=4.2, headlength=5, headaxislength=4.5, zorder=3)
    th = np.linspace(0, 2*PI, 200)
    axs[0].quiver(X, Y, 0*X, 0*X + 1, scale=4, **kw)
    for x in g:
        axs[0].plot([x, x], [-1.05, 1.05], color=GREY, lw=0.6)
    axs[1].quiver(X, Y, -Y, X, scale=3.6, **kw)
    for r in (0.28, 0.56, 0.84, 1.12):
        axs[1].plot(r*np.cos(th), r*np.sin(th), color=GREY, lw=0.6)
    axs[2].quiver(X, Y, Y, X, scale=3.6, **kw)
    h = np.linspace(-1.5, 1.5, 200)
    for r in (0.3, 0.6, 0.9):
        for s in (1, -1):
            axs[2].plot(s*r*np.cosh(h), r*np.sinh(h), color=GREY, lw=0.6)
            axs[2].plot(r*np.sinh(h), s*r*np.cosh(h), color=GREY, lw=0.6)
    for s in (1, -1):
        axs[2].plot([-1.05, 1.05], [-1.05*s, 1.05*s], color=RED, lw=1.2, ls="--")
    names = (r"translation $\partial_t$", r"rotation $x\,\partial_y-y\,\partial_x$", r"boost $x\,\partial_t+t\,\partial_x$")
    for ax, n, xl, yl in zip(axs, names, "xxx", "tyt"):
        ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), xticks=[], yticks=[], aspect="equal")
        ax.set_title(n, fontsize=9.5)
        ax.set_xlabel(f"${xl}$", labelpad=2)
        ax.set_ylabel(f"${yl}$", rotation=0, labelpad=6)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
    save(fig, "geo_killing")


def redshift():
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    x = np.concatenate([np.linspace(2, 2.05, 200), np.linspace(2.05, 20, 500)])
    ax.plot(x, np.sqrt(1 - 2/x), color=BLUE)
    M = 1.4*1.476625                           # km
    lo, hi = 11/M, 13/M
    ax.axvspan(lo, hi, color=RED, alpha=0.18, lw=0)
    ax.text(hi + 0.25, 0.30, "surface of a neutron star\n" r"($1.4\,M_\odot$, radius 11$-$13 km)", color=RED, fontsize=9, va="center")
    ax.plot([2, 2], [0, 1], color=GREY, ls="--", lw=1)
    ax.text(2.2, 0.06, "$r=2M$", color="k", fontsize=9, va="center")
    ax.axhline(1, color=GREY, lw=0.8, ls=":")
    ax.set(xlabel="$r/M$ of the emitter", ylabel=r"$\nu_\infty/\nu_{\rm em}$", xlim=(0, 20), ylim=(0, 1.05), xticks=range(0, 21, 2))
    save(fig, "geo_redshift")
    print("neutron star: nu ratio", np.sqrt(1 - 2/lo), np.sqrt(1 - 2/hi), "at 12 km", np.sqrt(1 - 2*M/12))


# ----------------------------------------------------------------------------- chapter 2
def TR(u, v):
    """Diagram coordinates (R, T) of the point with null coordinates (u, v)."""
    return np.arctan(v) - np.arctan(u), np.arctan(v) + np.arctan(u)


def tr(t, r):
    return TR(t - r, t + r)


BIG = np.tan(np.linspace(-PI/2 + 1e-6, PI/2 - 1e-6, 1500))
POS = np.tan(np.linspace(0, PI/2 - 1e-6, 1000))


def null_coordinates():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 3.05), gridspec_kw=dict(width_ratios=[1.12, 1], wspace=0.28))
    L = 2.0
    a.fill([0, L, L, 0], [-L, -L, L, L], color=BLUE, alpha=0.07, lw=0)
    for c in np.arange(-3.5, 3.6, 0.5):
        if abs(c) < 1e-9:
            continue
        r = np.array([max(0, -L - c), min(L, L - c)])
        if r[1] > r[0]:
            a.plot(r, r + c, color=GREY, lw=0.9)
        r = np.array([max(0, c - L), min(L, c + L)])
        if r[1] > r[0]:
            a.plot(r, c - r, color=RED, lw=0.9, ls=(0, (4, 2)))
    k = 1.55
    arrow(a, (-k*0.62, -k*0.62), (1.95, 1.95), BLUE, 1.6)
    arrow(a, (1.95, -1.95), (-k*0.8, k*0.8), BLUE, 1.6)
    arrow(a, (0, -L), (0, L + 0.35))
    arrow(a, (-1.3, 0), (L + 0.35, 0))
    a.text(0.08, L + 0.3, "$t$", va="center")
    a.text(L + 0.40, 0, "$r$", va="center")
    a.text(2.02, 2.08, "$v$", color=BLUE, va="center")
    a.text(-k*0.8 - 0.06, k*0.8 + 0.12, "$u$", color=BLUE, ha="right", va="center")
    a.text(L + 0.12, 1.05, "outgoing\n$u=$ const", color="k", fontsize=8.5, va="center")
    a.text(L + 0.12, -1.05, "ingoing\n$v=$ const", color=RED, fontsize=8.5, va="center")
    a.text(-1.32, -1.6, "$r=0$", fontsize=9, va="center")
    a.annotate("", (0, -1.6), (-0.72, -1.6), arrowprops=dict(arrowstyle="-", lw=0.7))
    a.set_xlim(-1.4, 3.1)
    a.set_ylim(-2.1, 2.45)
    clean(a)
    x = np.linspace(-9, 9, 400)
    b.plot(x, np.arctan(x), color=BLUE)
    for s, lab in ((1, r"$\pi/2$"), (-1, r"$-\pi/2$")):
        b.axhline(s*PI/2, color=GREY, lw=0.9, ls="--")
    b.spines["left"].set_position("zero")
    b.spines["bottom"].set_position("zero")
    b.set(xlim=(-9, 9.5), ylim=(-2, 2.1), xticks=[-8, -4, 4, 8], yticks=[-PI/2, PI/2])
    b.set_yticklabels([])
    b.text(-0.4, PI/2 + 0.06, r"$\pi/2$", ha="right", va="bottom")
    b.text(0.5, -PI/2 - 0.06, r"$-\pi/2$", ha="left", va="top")
    b.text(9.7, 0, "$u$", ha="left", va="center")
    b.text(2.6, 0.75, r"$\tilde u=\arctan u$", color=BLUE, ha="left", va="center")
    save(fig, "pen_null")


def triangle(ax):
    ax.plot([0, PI, 0], [PI, 0, -PI], color="k", lw=1.8)
    ax.plot([0, 0], [-PI, PI], color="k", lw=1.2)
    ax.plot([0, PI, 0], [PI, 0, -PI], "o", mfc="white", mec="k", ms=5, zorder=6)
    ax.text(0, PI + 0.13, r"$i^{\mathregular{+}}$", ha="center", va="bottom", fontsize=12)
    ax.text(0, -PI - 0.13, r"$i^{\mathregular{-}}$", ha="center", va="top", fontsize=12)
    ax.text(PI + 0.13, 0, "$i^0$", ha="left", va="center", fontsize=12)
    ax.text(2.12, 1.12, r"$\mathscr{I}^{\mathregular{+}}$", ha="left", va="bottom", fontsize=13)
    ax.text(2.12, -1.12, r"$\mathscr{I}^{\mathregular{-}}$", ha="left", va="top", fontsize=13)
    ax.text(-0.12, 0, "$r=0$", rotation=90, ha="right", va="center", fontsize=9)


def minkowski():
    fig, ax = plt.subplots(figsize=(2.9, 4.05))
    for r in (0.25, 0.5, 1, 2, 4):
        ax.plot(*tr(BIG, r), color=BLUE, lw=1.1)
    for t in (-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4):
        ax.plot(*tr(t, POS), color=RED, lw=1.0, ls=(0, (5, 2)))
    for r in (0.25, 0.5, 1, 2, 4):
        ax.text(*tr(0, r), f"${r:g}$", color=BLUE, fontsize=7.5, ha="center", va="center", bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), zorder=5)
    for t in (-4, -2, -1, -0.5, 0.5, 1, 2, 4):
        ax.text(-0.09, tr(t, 0)[1], f"${t:g}$", color=RED, fontsize=8, ha="right", va="center")
    triangle(ax)
    ax.text(1.5, 2.95, "$r=$ const", color=BLUE, fontsize=9.5)
    ax.plot([1.05, 1.43], [3.06, 3.06], color=BLUE, lw=1.1)
    ax.text(1.5, 2.55, "$t=$ const", color=RED, fontsize=9.5)
    ax.plot([1.05, 1.43], [2.66, 2.66], color=RED, lw=1.0, ls=(0, (5, 2)))
    ax.set_xlim(-0.45, 3.65)
    ax.set_ylim(-3.6, 3.65)
    clean(ax)
    save(fig, "pen_minkowski")


def worldline_P():
    """A world line r(t) with |dr/dt| < 1 everywhere, starting at i^- and ending at P."""
    t = np.concatenate([-np.logspace(5, 0.7, 700), np.linspace(-5, 0.9, 700)[1:]])
    r = 1.15 + 0.55*np.sin(1.25*t)/np.sqrt(1 + 0.05*t**2) + 0.16*t/np.sqrt(1 + 0.05*t**2)
    assert np.max(np.abs(np.diff(r)/np.diff(t))) < 0.95 and r.min() > 0
    return t, r


def rays():
    fig, ax = plt.subplots(figsize=(2.9, 4.05))
    t, r = worldline_P()
    RP, TP = tr(t[-1], r[-1])
    vp, up = (TP + RP)/2, (TP - RP)/2
    # causal past of P: v~ < vp and u~ < up, within the triangle
    ax.fill([RP, 0, 0, vp + PI/2], [TP, 2*up, -PI, vp - PI/2], color=GOLD, alpha=0.25, lw=0, zorder=0)
    ax.plot([RP, vp + PI/2], [TP, vp - PI/2], color=GOLD, lw=1.5)
    ax.plot([RP, 0], [TP, 2*up], color=GOLD, lw=1.5)
    for c in np.arange(-3, 3.01, 1)*PI/8:
        ax.plot([0, PI/2 - c], [2*c, PI/2 + c], color=GREY, lw=0.9)
        ax.plot([0, c + PI/2], [2*c, c - PI/2], color=RED, lw=0.9, ls=(0, (4, 2)))
    # one ray through the centre: ingoing until r=0, outgoing afterwards
    c = PI/8
    ax.plot([c + PI/2, 0], [c - PI/2, 2*c], color=RED, lw=2.2, ls=(0, (4, 1.5)), zorder=4)
    ax.plot([0, PI/2 - c], [2*c, PI/2 + c], color="k", lw=2.0, zorder=4)
    arrow(ax, (c + PI/2 - 0.55, c - PI/2 + 0.55), (c + PI/2 - 0.75, c - PI/2 + 0.75), RED, 1.8)
    arrow(ax, (0.72, 2*c + 0.72), (0.86, 2*c + 0.86), "k", 1.8)
    ax.plot(*tr(t, r), color=BLUE, lw=2, zorder=5)
    ax.plot(RP, TP, "ko", ms=5.5, zorder=6)
    ax.text(RP + 0.05, TP + 0.17, "$P$", ha="center", va="bottom", bbox=WHITE, zorder=6)
    i = np.argmin(np.abs(t + 0.35))
    q = tr(t[i], r[i])
    ax.text(q[0] + 0.13, q[1] - 0.10, r"$\gamma_P$", color=BLUE, ha="left", va="center", bbox=dict(boxstyle="round,pad=0.05", fc="#f1e2c4", ec="none"), zorder=6)
    triangle(ax)
    ax.annotate("outgoing radial ray,\n" r"$\tilde u=$ const", (0.45, 0.45 + PI/2), (1.15, 3.05), fontsize=8.5,
                va="center", arrowprops=dict(arrowstyle="-", lw=0.8))
    ax.annotate("ingoing radial ray,\n" r"$\tilde v=$ const", (PI*3/8 - 0.12, -PI*5/8 + 0.12), (2.05, -2.25),
                color=RED, fontsize=8.5, va="center", arrowprops=dict(arrowstyle="-", lw=0.8, color=RED))
    ax.annotate("causal past of $P$", (0.33, -2.35), (0.95, -3.02), fontsize=8.5, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", lw=0.8, color="k"))
    ax.set_xlim(-0.45, 3.65)
    ax.set_ylim(-3.6, 3.65)
    clean(ax)
    save(fig, "pen_rays")


def rindler():
    """1+1 Minkowski diamond (x of any sign) with accelerated observers, alpha = 1."""
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.fill([0, PI/2, PI, PI/2], [0, PI/2, 0, -PI/2], color=BLUE, alpha=0.08, lw=0)
    eta = np.linspace(-14, 14, 1500)
    for rho in (0.35, 1, 2.8):
        ax.plot(*TR(-rho*np.exp(-eta), rho*np.exp(eta)), color=BLUE, lw=2.0 if rho == 1 else 0.9)
    s = np.exp(np.linspace(-16, 16, 1500))
    for e in (-1.6, -0.8, 0, 0.8, 1.6):
        ax.plot(*TR(-s*np.exp(-e), s*np.exp(e)), color=GREY, lw=0.8, ls=":")
    # inertial observer x = 1, signals sent at equal intervals of t
    ax.plot(*TR(BIG - 1, BIG + 1), color=GREEN, lw=1.6, ls="-.")
    for t in (0.35, 0.65, 0.85):
        tau = -np.log(1 - t)
        v = np.linspace(t + 1, np.exp(tau), 50)
        ax.plot(*TR(np.full(50, t - 1), v), color=GOLD, lw=1.2)
        ax.plot(*TR(t - 1, np.exp(tau)), "o", color=GOLD, ms=3.5, zorder=6)
    ax.plot([-PI/2, PI/2], [-PI/2, PI/2], color=RED, lw=1.8, ls="--")
    ax.plot([-PI/2, PI/2], [PI/2, -PI/2], color=RED, lw=1.8, ls="--")
    ax.plot([0, PI, 0, -PI, 0], [PI, 0, -PI, 0, PI], color="k", lw=1.8)
    ax.plot([0, PI, 0, -PI], [PI, 0, -PI, 0], "o", mfc="white", mec="k", ms=5, zorder=6)
    for x, y, s_, ha, va in ((0, PI + .12, r"$i^{\mathregular{+}}$", "center", "bottom"), (0, -PI - .12, r"$i^{\mathregular{-}}$", "center", "top"),
                             (PI + .12, 0, "$i^0$", "left", "center"), (-PI - .12, 0, "$i^0$", "right", "center"),
                             (2.45, .85, r"$\mathscr{I}^{\mathregular{+}}$", "left", "bottom"), (2.45, -.85, r"$\mathscr{I}^{\mathregular{-}}$", "left", "top"),
                             (-2.45, .85, r"$\mathscr{I}^{\mathregular{+}}$", "right", "bottom"), (-2.45, -.85, r"$\mathscr{I}^{\mathregular{-}}$", "right", "top")):
        ax.text(x, y, s_, ha=ha, va=va, fontsize=12)
    ax.text(2.0, -0.2, "I", fontsize=12, ha="center", va="center", bbox=WHITE)
    ax.text(-0.45, 1.75, "II", fontsize=12, ha="center", va="center")
    ax.text(-1.6, 0, "I$'$", fontsize=12, ha="center", va="center")
    ax.text(-0.45, -1.75, "II$'$", fontsize=12, ha="center", va="center")
    ax.annotate("future horizon\n$t=x$", (1.40, 1.40), (1.75, 2.45), color=RED, fontsize=9, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.8, color=RED))
    q = TR(-np.exp(1.0), np.exp(-1.0))
    ax.annotate("accelerated\nobserver", q, (1.95, -2.35), color=BLUE, fontsize=9, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.8, color=BLUE))
    q = TR(2.0 - 1, 2.0 + 1)
    ax.annotate("inertial observer\nat $x=1/\\alpha$", TR(3.0 - 1, 3.0 + 1), (-3.35, 2.6), color=GREEN, fontsize=9, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.8, color=GREEN))
    ax.set_xlim(-3.55, 3.6)
    ax.set_ylim(-3.55, 3.65)
    clean(ax)
    save(fig, "pen_rindler")


def einstein_cylinder():
    """The strip (T, R) wrapped on a cylinder; Minkowski is the region |T| < pi - |R|.

    The cylinder has unit radius and the same scale for T, so light rays are at 45 degrees on its surface."""
    tilt, turn = np.radians(16), np.radians(48)       # R = 0 is turned to the left of the front

    def proj(R, T):
        ang = R - turn
        return np.sin(ang), T*np.cos(tilt) - np.cos(ang)*np.sin(tilt), np.cos(ang)

    fig, ax = plt.subplots(figsize=(3.6, 5.0))
    R = np.linspace(-PI, PI, 1201)
    H = 4.3
    # shade the wrapped diamond, back half lighter
    for sgn, al in ((-1, 0.10), (1, 0.26)):
        for a, b in zip(R[:-1:6], R[6::6]):
            m = (a + b)/2
            if np.sign(np.cos(m - turn)) == sgn:
                pa, pb = [proj(np.array([z, z]), np.array([PI - abs(z), -PI + abs(z)])) for z in (a, b)]
                ax.fill([pa[0][0], pb[0][0], pb[0][1], pa[0][1]], [pa[1][0], pb[1][0], pb[1][1], pa[1][1]],
                        color=BLUE, alpha=al, lw=0)
    for T in (-H, H):
        x, y, z = proj(np.linspace(0, 2*PI, 400), np.full(400, T))
        back = z < 0
        ax.plot(np.where(back, x, np.nan), np.where(back, y, np.nan), color=GREY, lw=0.9, ls="-" if T > 0 else ":")
        ax.plot(np.where(back, np.nan, x), np.where(back, np.nan, y), color=GREY, lw=0.9)
    for s in (1, -1):
        x, y, _ = proj(np.array([turn + s*PI/2]*2), np.array([-H, H]))
        ax.plot(x, y, color=GREY, lw=0.9)
    for s in (1, -1):
        x, y, z = proj(R, s*(PI - np.abs(R)))
        ax.plot(np.where(z >= 0, x, np.nan), np.where(z >= 0, y, np.nan), color="k", lw=1.8)
        ax.plot(np.where(z < 0, x, np.nan), np.where(z < 0, y, np.nan), color="k", lw=1.0, ls=(0, (3, 2)))
    T = np.linspace(-PI, PI, 50)
    x, y, z = proj(0*T, T)
    ax.plot(x, y, color=BLUE, lw=1.2)
    x, y, _ = proj(0.0, 0.0)
    ax.annotate("$r=0$", (x, y + 0.35), (-1.35, y + 0.35), color=BLUE, fontsize=9.5, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.8, color=BLUE))
    for (Rp, Tp, lab, dx, dy) in ((0, PI, r"$i^{\mathregular{+}}$", 0.02, 0.32), (0, -PI, r"$i^{\mathregular{-}}$", -0.02, -0.36), (PI, 0, "$i^0$", 0.62, 0.0)):
        x, y, z = proj(Rp, Tp)
        ax.plot(x, y, "o", mfc="white", mec="k", ms=5, zorder=6)
        ax.text(x + dx, y + dy, lab, ha="center", va="center", fontsize=12)
    for s, lab in ((1, r"$\mathscr{I}^{\mathregular{+}}$"), (-1, r"$\mathscr{I}^{\mathregular{-}}$")):
        x, y, _ = proj(1.35, s*(PI - 1.35))
        ax.text(x + 0.30, y + s*0.38, lab, ha="center", va="center", fontsize=12)
    x, y, _ = proj(0.95, 0)
    ax.annotate("Minkowski\nspacetime", (x, y - 0.5), (1.3, -1.5), fontsize=9.5, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.8))
    arrow(ax, (-1.6, -1.6), (-1.6, -0.6))
    ax.text(-1.7, -1.1, "$T$", ha="right", va="center")
    a = np.linspace(turn - 0.75, turn + 0.75, 60)
    x, y, _ = proj(a, np.full(60, -H - 0.35))
    ax.plot(x, y, color="k", lw=1)
    arrow(ax, (x[-2], y[-2]), (x[-1], y[-1]))
    ax.text(x[-1] + 0.14, y[-1], "$R$", va="center")
    ax.set_xlim(-2.3, 2.9)
    clean(ax)
    save(fig, "pen_einstein")


if __name__ == "__main__":
    for f in (light_cone, signals, proper_time, killing_fields, redshift,
              null_coordinates, minkowski, rays, rindler, einstein_cylinder):
        f()
