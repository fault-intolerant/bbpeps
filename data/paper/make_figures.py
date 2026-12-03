"""Draw the result figures of Sec. IV of the paper from the CSV files next to this script (8 pt text).

Run:  python3 data/paper/make_figures.py   (needs matplotlib; writes the PDF files next to this script)
gross_family() draws Fig. 9 (gross_ler_6x6.pdf, gross_ler_9x6.pdf, gross_ler_12x6.pdf), colour() Fig. 10
(colour_threshold.pdf) and coherent() Fig. 11 (coherent_gross.pdf).
The last lines print the crossings of successive sizes with bootstrap errors.
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = HERE
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})
# colour-blind-safe order (Okabe-Ito); every series also has its own marker
BLUE, ORANGE, GREEN, PINK = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
EB = dict(capsize=1.5, elinewidth=0.7, markersize=3.6, markeredgewidth=0.0)
W = 3.375  # PRL column width in inches


def read(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def gross_family():
    """Codes of the gross polynomials on 6x6, 9x6, 12x6 (gross_family.csv, written by make_csv.py):
    one plot per code, gross_ler_6x6.pdf, gross_ler_9x6.pdf, gross_ler_12x6.pdf, set side by side in one figure*.
    MLD is 1 - max q (the soft estimate of the failure rate)."""
    R = read("gross_family.csv")
    codes = ((6, r"$[[72,12,6]]$"), (9, r"$[[108,8,10]]$"), (12, r"$[[144,12,12]]$"))
    for Lx, name in codes:
        rr = [r for r in R if int(r["Lx"]) == Lx]
        p = np.array([float(r["p"]) for r in rr])
        col = lambda k: np.array([float(r[k]) for r in rr])
        fig, ax = plt.subplots(figsize=(2.3, 2.1))
        for key, lab, c, m in (("osd0", "BP+OSD-0", GREEN, "^"), ("osd_cs10", "BP+OSD-CS(10)", ORANGE, "s"),
                               ("soft", "MLD", BLUE, "o")):
            ax.errorbar(p, col(key), 1.96 * col(key + "_se"), color=c, marker=m, label=lab, **EB)
        ax.set_yscale("log")
        ax.set_xlabel(r"bit-flip probability $p$")
        ax.set_ylabel(r"logical error rate $p_{\mathrm{L}}$")
        ax.set_xlim(p.min() - 0.004, p.max() + 0.004)
        ax.set_ylim(0.004, 1.0)
        ax.set_yticks([0.01, 0.1, 1.0]); ax.set_yticklabels(["0.01", "0.1", "1"])
        ax.set_xticks([0.04, 0.06, 0.08, 0.10])
        if Lx == 12:
            h, l = ax.get_legend_handles_labels()
            ax.legend(h[::-1], l[::-1], frameon=False, loc="lower right", handlelength=1.6)
        ax.text(0.05, 0.93, name, transform=ax.transAxes, va="top")
        fig.tight_layout(pad=0.3)
        fig.savefig(os.path.join(HERE, f"gross_ler_{Lx}x6.pdf"))
        plt.close(fig)


def colour():
    R = read("colour_threshold.csv")
    sizes = (6, 9, 12, 15)
    style = {6: (BLUE, "o"), 9: (ORANGE, "s"), 12: (GREEN, "^"), 15: (PINK, "D")}
    fig, axes = plt.subplots(2, 1, figsize=(W, 4.0), sharex=True)
    D = {}
    for L in sizes:
        rr = [r for r in R if int(r["L"]) == L]
        p = np.array([float(r["p"]) for r in rr])
        D[L] = {"p": p}
        for ax, key in zip(axes, ("soft_fail", "Ic_over_k")):
            y = np.array([float(r[key]) for r in rr]); e = np.array([float(r[key + "_se"]) for r in rr])
            D[L][key] = (y, e)
            c, m = style[L]
            ax.errorbar(p, y, 1.96 * e, color=c, marker=m, label=rf"${L}\times{L}$", **EB)
    for ax in axes:
        ax.axvspan(0.107, 0.111, color="0.88", lw=0, zorder=0)   # p_c = 0.109(2), Katzgraber et al. 2009
    axes[0].set_ylabel(r"logical error rate $p_{\mathrm{L}}$")
    axes[1].set_ylabel(r"coherent information $I_c/k$")
    axes[1].set_xlabel(r"bit-flip probability $p$")
    axes[1].set_xticks([0.100, 0.105, 0.110, 0.115, 0.120])
    axes[0].legend(frameon=False, loc="upper left", handlelength=1.6)
    for ax, t in zip(axes, ("(a)", "(b)")):
        ax.text(0.95, 0.08 if t == "(a)" else 0.9, t, transform=ax.transAxes, ha="right", fontweight="bold")
    fig.tight_layout(pad=0.3, h_pad=0.4)
    fig.savefig(os.path.join(HERE, "colour_threshold.pdf"))
    return D


def coherent():
    """Coherent X rotations on the gross code (Sec. IV D), from coherent_gross.csv (written by
    make_coherent.py): p_L of the Pauli twirl with MLD, 1 - F_e of the rotation with the MLD decision and
    1 - F_e^coh of the rotation with the best Pauli correction (the three quantities of Sec. IV D). The CSV also has the paired differences
    quoted in the text and the two smaller codes.
    PNG: gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=png16m -r600 -dTextAlphaBits=4 -dGraphicsAlphaBits=4
         -sOutputFile=coherent_gross.png coherent_gross.pdf"""
    rr = [r for r in read("coherent_gross.csv") if int(r["Lx"]) == 12]
    col = lambda k: np.array([float(r[k]) for r in rr])
    p = col("p")
    fig, ax = plt.subplots(figsize=(W, 2.45))
    for key, lab, c, m in (("coh", r"$1-F_e^{\mathrm{coh}}$", GREEN, "^"), ("rot", r"$1-F_e$", ORANGE, "s"),
                           ("tw", r"$p_{\mathrm{L}}$ (twirl)", BLUE, "o")):
        ax.errorbar(p, col(key), 1.96 * col(key + "_se"), color=c, marker=m, label=lab, **EB)
    ax.set_yscale("log")
    ax.set_xlabel(r"$p=\sin^2\theta$")
    ax.set_ylabel("infidelity")
    ax.set_xlim(p.min() - 0.004, p.max() + 0.004)
    ax.set_xticks([0.04, 0.06, 0.08, 0.10])
    ax.set_ylim(0.004, 1.0)
    ax.set_yticks([0.01, 0.1, 1.0]); ax.set_yticklabels(["0.01", "0.1", "1"])
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, loc="lower right", handlelength=1.6)
    ax.text(0.05, 0.93, r"$[[144,12,12]]$", transform=ax.transAxes, va="top")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(HERE, "coherent_gross.pdf"))
    plt.close(fig)


def crossing(p, d):
    """Root of the piecewise-linear interpolation of d(p) closest to the middle of the grid; nan if none."""
    roots = [p[i] - d[i] * (p[i + 1] - p[i]) / (d[i + 1] - d[i]) for i in range(len(p) - 1) if d[i] * d[i + 1] <= 0 and d[i] != d[i + 1]]
    return min(roots, key=lambda x: abs(x - p.mean())) if roots else np.nan


def crossings(D, nboot=4000, seed=1):
    rng = np.random.default_rng(seed)
    for key in ("soft_fail", "Ic_over_k"):
        for a, b in ((6, 9), (9, 12), (12, 15)):
            p = D[a]["p"]; (ya, ea), (yb, eb) = D[a][key], D[b][key]
            x0 = crossing(p, yb - ya)
            xs = np.array([crossing(p, rng.normal(yb, eb) - rng.normal(ya, ea)) for _ in range(nboot)])
            ok = ~np.isnan(xs)
            lo, hi = np.percentile(xs[ok], [2.5, 97.5])
            print(f"colour {key:10s} {a:2d}->{b:2d}: {x0:.4f} +- {xs[ok].std():.4f}  95% [{lo:.4f}, {hi:.4f}]  root found in {ok.mean():.3f} of resamples")


if __name__ == "__main__":
    gross_family()
    coherent()
    crossings(colour())
