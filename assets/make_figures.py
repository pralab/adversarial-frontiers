"""Regenerate the static figures used in the tutorial.

    python assets/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import ens_runner as er  # noqa: E402

REF = np.load(er.REFERENCE, allow_pickle=True)
plt.rcParams["figure.dpi"] = 200


def curve_basics(out: Path) -> None:
    """Panel A: a toy staircase. Panel B: two real curves that cross."""
    d = np.array([0.20, 0.35, 0.35, 0.62, 0.90, 1.40, np.inf, np.inf])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 4.0), constrained_layout=True)

    xs = np.linspace(0, 1.8, 900)
    rho = (np.where(np.isfinite(d), d, np.inf)[None, :] > xs[:, None]).mean(axis=1)
    a1.step(xs, rho, where="post", color="#1D4ED8", lw=2.4)
    for v in d[np.isfinite(d)]:
        a1.plot([v], [0], marker="|", ms=11, color="#1D4ED8", clip_on=False)
    a1.annotate("two samples share\nthis distance → double step", xy=(0.35, 0.625),
                xytext=(0.52, 0.80), fontsize=8.5, color="0.25",
                arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
    a1.annotate("2 of 8 never broken →\nthe curve never reaches 0", xy=(1.60, 0.255),
                xytext=(0.86, 0.55), fontsize=8.5, color="0.25",
                arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
    a1.set_title("A. Eight samples, one curve", fontsize=11, loc="left")
    a1.set_xlabel(r"budget $\varepsilon$")
    a1.set_ylabel(r"robust accuracy $\rho(\varepsilon)$")
    a1.set_xlim(0, 1.8)
    a1.set_ylim(0, 1.02)
    a1.grid(alpha=0.3)

    F, ids, labels = REF["L2/frontier"], list(REF["L2/ids"]), REF["L2/labels"]
    emax = float(REF["L2/eps_max"])
    for cid, colour in (("C19", "#B91C1C"), ("C9", "#1D4ED8")):
        i = ids.index(cid)
        gx, gy = er.robustness_curve(F[i], emax, n=900)
        a2.plot(gx, gy, color=colour, lw=2.4, label=f"{cid} {labels[i]}")
    a2.axvline(er.REF_EPS[("cifar10", "L2")], color="0.35", lw=1.1, ls=":")
    a2.annotate("they swap here", xy=(0.745, 0.482), xytext=(1.02, 0.60), fontsize=8.5,
                color="0.25", arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
    a2.set_title(r"B. Two of the models we tested, under $\ell_2$", fontsize=11, loc="left")
    a2.set_xlabel(r"budget $\varepsilon = \|\delta\|_2$")
    a2.set_xlim(0, 2.0)
    a2.set_ylim(0, 1.02)
    a2.grid(alpha=0.3)
    a2.legend(fontsize=9)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    curve_basics(ROOT / "assets" / "curve_basics.png")
