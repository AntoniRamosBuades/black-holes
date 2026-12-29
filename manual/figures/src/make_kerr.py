"""Figures of the chapter "The Kerr black hole".

Run:  python make_kerr.py            (all the figures)
Every curve is computed from the formulas of the chapter; units G = c = M = 1 unless stated.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path
from scipy.integrate import solve_ivp
from figstyle import BLUE, RED, GREY, GREEN, GOLD, save

PI = np.pi


# --------------------------------------------------------------------------- the two sheets
def fig_sheets():
    """Meridional plane in Kerr-Schild coordinates: confocal ellipses and hyperbolae, a = 1."""
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    th, rr = np.linspace(0, 2*PI, 400), np.linspace(0, 6, 300)
    box = dict(fc="white", ec="none", pad=0.8)
    off, h, w = 9.4, 3.75, 3.95
    for X, sign in ((0, 1), (off, -1)):
        clip = plt.Rectangle((X - w, -h), 2*w, 2*h, transform=ax.transData)
        def draw(x, z, **k):
            ax.plot(X + x, z, **k)[0].set_clip_path(clip)
        for r in (0.5, 1, 2, 3):                       # r_- = a/2 and r_+ = 2a when a = 0.8 M
            hor = sign > 0 and r in (0.5, 2)
            draw(np.sqrt(r*r + 1)*np.sin(th), r*np.cos(th), color=BLUE,
                 ls="-" if hor else (0, (5, 3)), lw=1.9 if hor else 1.0)
        for deg in (15, 30, 45, 60, 75):
            s, c = np.sin(np.radians(deg)), np.cos(np.radians(deg))
            for sx in (1, -1):
                for sz in (1, -1):
                    draw(sx*np.sqrt(rr**2 + 1)*s, sz*rr*c, color=GREY, lw=0.8)
        ax.plot([X, X], [-h, h], color="k", lw=0.7)
        for sx in (1, -1):
            ax.plot([X + sx, X + sx*w], [0, 0], color="k", lw=0.7)
        top, bot = (RED, GREEN) if sign > 0 else (GREEN, RED)
        ax.plot([X - 1, X + 1], [0.06, 0.06], color=top, lw=2.2, solid_capstyle="butt")
        ax.plot([X - 1, X + 1], [-0.06, -0.06], color=bot, lw=2.2, solid_capstyle="butt")
        ax.plot([X - 1, X + 1], [0, 0], "o", color="k", ms=5, zorder=12)
        ax.text(X, h + 0.15, r"sheet $r>0$" if sign > 0 else r"sheet $r<0$", ha="center", va="bottom")
        labels = (r"$r_-$", r"$a$", r"$r_+$", r"$3a$") if sign > 0 else (r"$-\frac{a}{2}$", r"$-a$", r"$-2a$", r"$-3a$")
        for r, l in zip((0.5, 1, 2, 3), labels):
            t = np.radians(-22 if r > 0.5 else -140*sign)
            ax.text(X + np.sqrt(r*r + 1)*np.sin(t), r*np.cos(t) - (0.06 if r == 0.5 else 0), l, color=BLUE, ha="center", va="center",
                    fontsize=8.5, bbox=box)
        # on the sheet r<0 the angles theta < pi/2 lie at z < 0
        for deg, r in ((30, 3.45), (60, 2.9)):
            x, z = np.sqrt(r*r + 1)*np.sin(np.radians(deg)), r*np.cos(np.radians(deg))
            for zz, d in ((sign*z, deg), (-sign*z, 180 - deg)):
                ax.text(X + x, zz, rf"${d}^\circ$", color="#4a5058", ha="center", va="center", fontsize=8, bbox=box)
        ax.text(X - sign*2.95, 0, "equator", fontsize=8.5, ha="center", va="center", bbox=box)
    ax.annotate("ring", (-1.03, 0.07), (-2.35, 0.62), fontsize=8.5, bbox=box, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.7))
    M = Path.MOVETO; C = Path.CURVE4                  # identifications of the faces of the disc
    for sg, col in ((1, RED), (-1, GREEN)):
        verts = [(0.5, 0.12*sg), (1.6, 3.4*sg), (off/2 - 1.0, 1.7*sg), (off/2, 0.95*sg),
                 (off/2 + 1.7, -0.35*sg), (off - 2.2, -2.3*sg), (off - 0.5, -0.14*sg)]
        ax.add_patch(FancyArrowPatch(path=Path(verts, [M] + [C]*6), arrowstyle="<|-|>", mutation_scale=9,
                                     color=col, fc="none", lw=1.5, zorder=10))
    ax.set_xlim(-w, off + w); ax.set_ylim(-h, h + 0.7); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "kerr-sheets")


# --------------------------------------------------------------------------- principal null rays
def fig_congruence():
    """Ingoing principal null rays are straight lines of the flat Kerr-Schild background."""
    a = 0.8
    rp, rm = 1 + np.sqrt(1 - a*a), 1 - np.sqrt(1 - a*a)
    fig = plt.figure(figsize=(6.3, 3.1))
    ax = fig.add_axes([-0.04, -0.08, 0.52, 1.14], projection="3d")
    phis = np.linspace(0, 2*PI, 16, endpoint=False)
    for deg, col in ((50, BLUE), (20, RED)):
        s, c = np.sin(np.radians(deg)), np.cos(np.radians(deg))
        for p in phis:
            r = np.array([2.2, -2.2]) if deg == 50 else np.array([2.6, -2.6])
            w = (r + 1j*a)*np.exp(1j*p)*s
            ax.plot(w.real, w.imag, r*c, color=col, lw=0.8)
    f = np.linspace(0, 2*PI, 200)
    ax.plot(a*np.cos(f), a*np.sin(f), 0*f, color="k", lw=2.4)
    ax.set_box_aspect((1, 1, 1.15), zoom=1.42); ax.view_init(16, 20); ax.set_axis_off()
    ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7); ax.set_zlim(-2.3, 2.3)
    fig.text(0.015, 0.90, r"(a)"); fig.text(0.535, 0.90, r"(b)")
    fig.text(0.385, 0.93, r"$\theta=20^\circ$", color=RED, fontsize=9)
    fig.text(0.425, 0.62, r"$\theta=50^\circ$", color=BLUE, fontsize=9)

    bx = fig.add_axes([0.54, 0.02, 0.46, 0.96]); bx.set_aspect("equal"); bx.axis("off")
    for p in np.linspace(0, 2*PI, 16, endpoint=False):
        r = np.array([3.4, 0]); w = (r + 1j*a)*np.exp(1j*p)
        bx.plot(w.real, w.imag, color=GREY, lw=0.9)
        w1, w2 = [(q + 1j*a)*np.exp(1j*p) for q in (2.75, 2.45)]
        bx.annotate("", (w2.real, w2.imag), (w1.real, w1.imag),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9, mutation_scale=8, shrinkA=0, shrinkB=0))
    for R, ls, lw, col in ((a, "-", 2.4, "k"), (np.hypot(rm, a), "--", 1.4, BLUE), (np.hypot(rp, a), "-", 1.7, BLUE)):
        bx.plot(R*np.cos(f), R*np.sin(f), color=col, ls=ls, lw=lw)
    box = dict(fc="white", ec="none", pad=0.6)
    bx.text(0, 0, "ring\n$r=0$", ha="center", va="center", fontsize=8.5)
    bx.text(-1.0*np.cos(0.6)*1.02, -1.02*np.sin(0.6)*1.0, r"$r_-$", color=BLUE, ha="center", va="center", bbox=box, fontsize=9)
    bx.text(-1.79*np.cos(0.6), -1.79*np.sin(0.6), r"$r_+$", color=BLUE, ha="center", va="center", bbox=box, fontsize=9)
    bx.annotate("", (0.55*np.cos(2.2), 0.55*np.sin(2.2)), (0.55*np.cos(0.9), 0.55*np.sin(0.9)),
                arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=0.35", color="k", lw=1))
    bx.set_xlim(-3.55, 3.55); bx.set_ylim(-3.55, 3.55)
    save(fig, "kerr-congruence")


# --------------------------------------------------------------------------- Penrose diagrams
def tortoise(r, kind, par):
    """r_* with r_*(0) = 0; Kerr axis: dr_*/dr = (r^2+a^2)/Delta, RN: r^2/Delta.  M = 1."""
    d = np.sqrt(1 - par**2); rp, rm = 1 + d, 1 - d
    if kind == "kerr":
        cp, cm = (rp**2 + par**2)/(2*d), (rm**2 + par**2)/(2*d)
    else:
        cp, cm = rp**2/(2*d), rm**2/(2*d)
    F = lambda x: x + cp*np.log(np.abs(x - rp)) - cm*np.log(np.abs(x - rm))
    return F(r) - F(0.0)


def fig_penrose():
    par, ell = 0.8, 3.0
    rp, rm = 1.6, 0.4
    # block type -> null coordinates (X, Y), both increasing to the future
    null = {"I": lambda t, s: (t - s, t + s), "I'": lambda t, s: (s - t, -t - s),
            "II": lambda t, s: (s - t, s + t), "II'": lambda t, s: (t - s, -t - s),
            "III": lambda t, s: (s - t, -t - s), "III'": lambda t, s: (t - s, t + s)}
    tiles = [((0, 0), "I"), ((1, -1), "I'"), ((1, 0), "II"), ((0, -1), "II'"),
             ((1, 1), "III"), ((2, 0), "III'"), ((-1, -1), "III"), ((0, -2), "III'")]

    def point(tile, X, Y):
        p, q = tile[0]*PI + np.arctan(X/ell), tile[1]*PI + np.arctan(Y/ell)
        return q - p, q + p

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 4.75))
    t = ell*np.tan(np.linspace(-1, 1, 801)*(PI/2 - 1e-4))
    for ax, kind in zip(axes, ("rn", "kerr")):
        for tile, name in tiles:
            f = null[name]
            rc = {"I": (1.75, 2.3, 3.6, 7.5), "II": (0.55, 0.9, 1.3), "III": (0.3, -2, -8)}[name.strip("'")]
            stars = [tortoise(r, kind, par) for r in rc]
            star = t                                    # along t = const we use r_* itself as parameter
            if kind == "rn" and name.startswith("III"): # here 0 < r_* < infinity; two values of r close to r_-
                stars, star = (1.0, 3.5), t[t >= 0]
            for s0 in stars:
                ax.plot(*point(tile, *f(t, s0)), color=BLUE, lw=0.8)
            for t0 in (-4, 0, 4):
                ax.plot(*point(tile, *f(t0, star)), color=RED, lw=0.7, ls=(0, (4, 2.5)))
            # r = 0
            if name in ("III", "III'"):
                R, T = point(tile, *f(t, 0.0))
                if kind == "rn":
                    k = np.linspace(T.min(), T.max(), 46)
                    ax.plot(R[0] + 0.13*(-1)**np.arange(46), k, color="k", lw=1.2)
                else:
                    ax.plot(R, T, color=GREEN, lw=1.7)
            # edges
            R0, T0 = tile[1]*PI - tile[0]*PI, tile[1]*PI + tile[0]*PI
            corners = {"t": (R0, T0 + PI), "r": (R0 + PI, T0), "b": (R0, T0 - PI), "l": (R0 - PI, T0)}
            hor = dict(color="k", lw=1.3, ls=(0, (5, 2)))
            inf = dict(color="k", lw=1.6)
            right_out = name in ("I", "III"); left_out = name in ("I'", "III'")
            for e, out in ((("t", "r"), right_out), (("r", "b"), right_out), (("b", "l"), left_out), (("l", "t"), left_out)):
                if out and kind == "rn" and name.startswith("III"):
                    continue
                (x1, y1), (x2, y2) = corners[e[0]], corners[e[1]]
                ax.plot([x1, x2], [y1, y2], **(inf if out else hor))
            ax.text(R0, T0 + (1.25 if name in ("II", "II'") else 0), name.replace("'", r"$'$"), ha="center", va="center",
                    fontsize=11, weight="bold", bbox=dict(fc="white", ec="none", pad=1.0)) if not name.startswith("III") else None
            if name.startswith("III"):
                x = R0 + (-1 if name == "III" else 1)*1.55
                ax.text(x, T0, name.replace("'", r"$'$"), ha="center", va="center", fontsize=11, weight="bold",
                        bbox=dict(fc="white", ec="none", pad=1.0))
        # continuation above and below
        for sgn in (1, -1):
            for x in (0.0, -2*PI):
                e = 0.9
                ax.plot([x, x + (e if x < 0 else -e)], [3*sgn*PI, 3*sgn*PI + sgn*e], color="k", lw=1.3, ls=(0, (5, 2)))
            ax.text(-PI, sgn*(3*PI + 0.25), r"$\vdots$", ha="center", va="center", fontsize=13)
        s = dict(fontsize=8.5, ha="center", va="center")
        w = dict(fc="white", ec="none", pad=0.4)
        ax.text(0.25, PI + 0.05, r"$i^+$", ha="left", va="center", fontsize=8.5)
        ax.text(0.25, -PI - 0.05, r"$i^-$", ha="left", va="center", fontsize=8.5)
        ax.text(PI + 0.12, 0, r"$i^0$", ha="left", va="center", fontsize=8.5)
        ax.text(PI/2 + 0.55, PI/2 + 0.35, r"$\mathscr{I}^+$", **s); ax.text(PI/2 + 0.55, -PI/2 - 0.35, r"$\mathscr{I}^-$", **s)
        ax.text(-PI/2 + 0.0, PI/2, r"$r_+$", bbox=w, **s); ax.text(-PI/2, -PI/2, r"$r_+$", bbox=w, **s)
        ax.text(-PI/2 - 0.0, 3*PI/2, r"$r_-$", bbox=w, **s); ax.text(-3*PI/2, 3*PI/2, r"$r_-$", bbox=w, **s)
        ax.text(-3*PI/2, PI/2, r"$r_+$", bbox=w, **s); ax.text(-3*PI/2, -PI/2, r"$r_+$", bbox=w, **s)
        if kind == "rn":
            ax.text(0.35, 2*PI, "$r=0$", ha="left", va="center", fontsize=8.5)
            ax.text(0.35, 2*PI - 0.75, "singular", ha="left", va="center", fontsize=8.5)
            ax.set_title(r"(a) Reissner--Nordström, $Q=0.8M$".replace("--", "–"), fontsize=9.5)
        else:
            ax.text(0.0, 2*PI + 0.9, "$r=0$", color=GREEN, bbox=w, **s)
            ax.text(PI/2 + 0.2, 5*PI/2 + 0.45, r"$r=-\infty$", rotation=-45, **s)
            ax.text(PI/2 + 0.3, 3*PI/2 - 0.45, r"$r=-\infty$", rotation=45, **s)
            ax.set_title(r"(b) Kerr, axis $\theta=0$, $a=0.8M$", fontsize=9.5)
        ax.set_xlim(-3*PI - 0.3, PI + 0.9); ax.set_ylim(-3*PI - 1, 3*PI + 1)
        ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(wspace=0.02, left=0, right=1, top=0.95, bottom=0)
    save(fig, "kerr-penrose")


# --------------------------------------------------------------------------- characteristic radii
def r_isco(a, s):
    z1 = 1 + (1 - a*a)**(1/3)*((1 + a)**(1/3) + (1 - a)**(1/3))
    z2 = np.sqrt(3*a*a + z1*z1)
    return 3 + z2 - s*np.sqrt((3 - z1)*(3 + z1 + 2*z2))


def r_photon(a, s):
    return 2*(1 + np.cos(2/3*np.arccos(-s*a)))


def fig_radii():
    a = 1 - np.linspace(1, 0, 600)**3
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 2.95), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax.fill_between(a, 0, 1 + np.sqrt(1 - a*a), color="0.85", lw=0)
    ax.plot(a, 1 + np.sqrt(1 - a*a), color="k", lw=1.6)
    for s, ls in ((1, "-"), (-1, "--")):
        ax.plot(a, r_isco(a, s), color=BLUE, ls=ls); ax.plot(a, r_photon(a, s), color=RED, ls=ls)
        bx.plot(a, 100*(1 - np.sqrt(1 - 2/(3*r_isco(a, s)))), color=BLUE, ls=ls)
    ax.text(0.42, 7.55, "ISCO, retrograde", color=BLUE, ha="right", fontsize=8.5)
    ax.text(0.40, 5.05, "ISCO, prograde", color=BLUE, ha="left", fontsize=8.5)
    ax.text(0.99, 4.25, "photon, retrograde", color=RED, ha="right", fontsize=8.5)
    ax.annotate("photon, prograde", (0.30, r_photon(0.30, 1)), (0.03, 1.15), color=RED, fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=RED, lw=0.7, shrinkB=0))
    ax.text(0.30, 0.35, "inside the horizon", fontsize=8.5)
    ax.text(0.64, 1.18, "$r_+$", fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 9.3); ax.set_xlabel("$a/M$"); ax.set_ylabel("$r/M$")
    bx.set_xlim(0, 1); bx.set_ylim(0, 45); bx.set_xlabel("$a/M$")
    bx.set_ylabel(r"$1-E_{\mathrm{ISCO}}$  [%]")
    bx.text(0.60, 12.5, "prograde", color=BLUE, ha="right", fontsize=8.5)
    bx.text(0.60, 1.0, "retrograde", color=BLUE, ha="right", fontsize=8.5)
    bx.axhline(100*(1 - 1/np.sqrt(3)), color=GREY, lw=0.7, ls=":")
    bx.text(0.03, 40, r"$1-1/\sqrt{3}=42.3\,\%$", color="#4a5058", fontsize=8.5)
    ax.set_title("(a)", loc="left", fontsize=10); bx.set_title("(b)", loc="left", fontsize=10)
    fig.tight_layout(w_pad=1.5)
    save(fig, "kerr-radii")


# --------------------------------------------------------------------------- equatorial orbits
def rhs(lam, y, a, E, L, k):
    """y = (r, dr/dlam, phi, t); radial equation differentiated once to pass turning points."""
    r, w, _, _ = y
    D = r*r - 2*r + a*a; B = r*r + a*a + 2*a*a/r
    x2 = (L - a*E)**2
    acc = -k/r**2 - (a*a*(E*E - k) - L*L)/r**3 - 3*x2/r**4
    return [w, acc, ((1 - 2/r)*L + 2*a*E/r)/D, (B*E - 2*a*L/r)/D]


def rdot2(r, a, E, L, k):
    return E*E - k + 2*k/r + (a*a*(E*E - k) - L*L)/r**2 + 2*(L - a*E)**2/r**3


def orbit(a, E, L, k, r0, sign, lam, rstop=None, rmax=1e9):
    hit = lambda l, y, *p: y[0] - (rstop or -1); hit.terminal = True
    out = lambda l, y, *p: y[0] - rmax; out.terminal = True; out.direction = 1
    w0 = sign*np.sqrt(max(rdot2(r0, a, E, L, k), 0))
    s = solve_ivp(rhs, (0, lam), [r0, w0, 0, 0], args=(a, E, L, k), events=(hit, out),
                  rtol=1e-10, atol=1e-12, max_step=lam/4000 if lam < 500 else 0.5)
    err = np.max(np.abs(s.y[1]**2 - rdot2(s.y[0], a, E, L, k)))
    print(f"  a={a} E={E:.5f} L={L:.4f}: {s.t.size} points, error of the radial equation {err:.1e}")
    return s


def turning_EL(a, r1, r2):
    """E and L of the prograde bound orbit with turning points r1 < r2."""
    from scipy.optimize import fsolve
    return fsolve(lambda z: [rdot2(r1, a, *z, 1), rdot2(r2, a, *z, 1)], [0.93, 2.6], xtol=1e-13)


def fig_orbits():
    a = 0.9; d = np.sqrt(1 - a*a); rp, rm = 1 + d, 1 - d
    f = np.linspace(0, 2*PI, 300)
    xy = lambda r, p: (np.sqrt(r*r + a*a)*np.cos(p), np.sqrt(r*r + a*a)*np.sin(p))
    sharp = lambda r: a/(rp - rm)*np.log(np.abs((r - rp)/(r - rm)))
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.35))
    for ax in axes:
        ax.fill(*xy(rp, f), color="0.55", lw=0); ax.plot(*xy(2.0, f), color=GOLD, lw=1.0, ls="--")
        ax.set_aspect("equal"); ax.axis("off")
    ax = axes[0]                                    # dropped from rest with L = 0
    r0 = 6.0; B = r0**2 + a*a + 2*a*a/r0; D = r0**2 - 2*r0 + a*a
    s = orbit(a, np.sqrt(D/B), 0.0, 1, r0, -1, 60, rstop=rp + 1e-5)
    ax.plot(*xy(s.y[0], s.y[2]), color=BLUE, lw=1.1)
    ax.plot(*xy(s.y[0], s.y[2] + sharp(s.y[0]) - sharp(r0)), color=RED, lw=1.3, ls=(0, (4, 2)))
    ax.plot(*xy(r0, 0), "o", color="k", ms=3.5)
    ax.set_xlim(-2.6, 6.6); ax.set_ylim(-4.6, 4.6)
    ax.set_title("(a) dropped, $L=0$", fontsize=9)
    ax.annotate(r"$\phi$", xy(*[v[np.argmin(abs(s.y[0] - 3.2))] for v in (s.y[0], s.y[2])]), (3.6, 2.0), color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
    i = np.argmin(abs(s.y[0] - 3.2))
    ax.annotate(r"$\tilde\varphi$", xy(s.y[0][i], s.y[2][i] + sharp(s.y[0][i]) - sharp(r0)), (3.6, -2.0), color=RED,
                arrowprops=dict(arrowstyle="-", color=RED, lw=0.6))
    ax = axes[1]                                    # bound orbit
    E, L = turning_EL(a, 3.0, 12.0)
    s = orbit(a, E, L, 1, 12.0, -1, 900)
    ax.plot(*xy(s.y[0], s.y[2]), color=BLUE, lw=0.8)
    ax.set_xlim(-12.6, 12.6); ax.set_ylim(-12.6, 12.6); ax.set_title("(b) bound, prograde", fontsize=9)
    ax = axes[2]                                    # light rays with the same |b|
    b = 6.9
    for sg, col, lab in ((1, BLUE, "+"), (-1, RED, "-")):
        s = orbit(a, 1.0, sg*b, 0, 60.0, -1, 300, rstop=rp + 1e-4, rmax=62)
        r, p = s.y[0], s.y[2]
        p = p + PI + sg*np.arcsin(b/60.0)         # comes from the left, impact parameter b
        ax.plot(*xy(r, p), color=col, lw=1.3, ls="-" if sg > 0 else "--")
        print("   deflection [deg]", np.degrees(sg*(p[-1] - p[0]) - (PI - 2*np.arcsin(b/61))), "rmin", r.min())
    ax.set_xlim(-11, 11); ax.set_ylim(-11, 11); ax.set_title(r"(c) light, $b=\pm6.9M$", fontsize=9)
    ax.text(-10.8, -8.7, "$b>0$", color=BLUE, fontsize=8.5); ax.text(-10.8, 7.7, "$b<0$", color=RED, fontsize=8.5)
    for ax, R in zip(axes, (0.95, 0.0, 0.0)):
        if R:
            ax.annotate("", (R*np.cos(2.3), R*np.sin(2.3)), (R*np.cos(0.8), R*np.sin(0.8)),
                        arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=0.4", color="w", lw=1.1))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0.05)
    save(fig, "kerr-orbits")


if __name__ == "__main__":
    fig_sheets(); fig_congruence(); fig_penrose(); fig_radii(); fig_orbits()
