# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "matplotlib",
#     "torch",
#     "torchvision",
#     "adv-lib",
#     "robustbench @ git+https://github.com/RobustBench/robustbench.git",
#     "setuptools<81",
# ]
#
# # robustbench imports pkg_resources at runtime and visdom's sdist imports it
# # at build time; setuptools 81 dropped it, so pin an older one for both.
# [tool.uv.extra-build-dependencies]
# visdom = ["setuptools<81"]
# ///

import marimo

__generated_with = "0.23.5"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Adversarial Frontiers
    ## Evaluating robustness across the whole perturbation range

    Robust accuracy is almost always reported as one number: the fraction of samples
    that survive an attack at a fixed budget $\varepsilon$. Robustness is really a
    function of that budget, and one number samples it at a single point.

    That number usually comes from **AutoAttack**, the standard tool for robustness
    evaluation and the engine behind RobustBench. It is strong and parameter-free,
    and three limitations follow from its design.

    1. **Curves cross.** A ranking read at one $\varepsilon$ does not survive a
       change of $\varepsilon$: under $\ell_2$ on CIFAR-10, **17 of 20 defenses move
       by five or more positions**.
    2. **A fixed ensemble cannot say how far it is from the worst case.** High robust
       accuracy may mean a strong defense, or a weak attack.
    3. **There is no lever for compute.** The defense sets the query count, from
       **192 to 6691 queries per sample** across the models we studied.

    Our answer is to measure the whole curve. A pool of **minimum-norm attacks**
    across $\ell_0, \ell_1, \ell_2, \ell_\infty$ asks how small a perturbation
    breaks each sample, so one run covers every budget at once. Sharing a fixed query
    budget among them and keeping the best result per sample gives the **attack
    frontier**. The hardest envelope over a pool of defenses gives the **defense
    frontier**, and scoring against that oracle gives **DOI**, a ranking that holds at
    every $\varepsilon$.
    """)
    return


@app.cell(hide_code=True)
def _():
    import importlib
    import importlib.util
    import site
    import subprocess
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import torch

    REPO = "https://github.com/pralab/adversarial-frontiers"

    # adv-lib depends on visdom, whose sdist build imports pkg_resources, dropped
    # in setuptools 81. Hosted runners install packages one at a time, so the
    # script header above is not consulted; this constraint file is exported to
    # the environment instead and applies to every uv build in this session.
    import os
    import tempfile

    _c = Path(tempfile.gettempdir()) / "af-build-constraints.txt"
    _c.write_text("setuptools<81\n")
    os.environ["UV_BUILD_CONSTRAINT"] = str(_c)
    os.environ.setdefault("PIP_CONSTRAINT", str(_c))

    def _install(*spec):
        """uv if present, pip otherwise. Returns True on success."""
        for cmd in (["uv", "pip", "install", "--python", sys.executable],
                    [sys.executable, "-m", "pip", "install"]):
            try:
                if subprocess.run([*cmd, *spec], capture_output=True,
                                  text=True, env=os.environ).returncode == 0:
                    return True
            except FileNotFoundError:
                continue
        return False

    def _need(module):
        return importlib.util.find_spec(module) is None

    # Satisfy the awkward dependencies here rather than leaving them to the
    # notebook runner, which installs one module at a time by name and fails on
    # all three: pkg_resources is not a distribution, adv-lib needs the build
    # constraint above, and robustbench on PyPI omits autoattack, which is on git.
    if _need("pkg_resources"):
        _install("setuptools<81")
    if _need("adv_lib"):
        _install("adv-lib")
    if _need("robustbench") or _need("autoattack"):
        _install("robustbench @ git+https://github.com/RobustBench/robustbench.git")

    # the interpreter is already running, so it has to be told to look again
    importlib.invalidate_caches()
    for _p in site.getsitepackages() + [site.getusersitepackages()]:
        if _p not in sys.path:
            sys.path.append(_p)

    # molab and marimo.app fetch the notebook file on its own, so the rest of the
    # repository has to be pulled in when it is not already sitting next to it.
    HERE = Path(__file__).parent
    ROOT = HERE if (HERE / "src" / "ens_runner.py").exists() else HERE / "adversarial-frontiers"
    if not (ROOT / "src" / "ens_runner.py").exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(ROOT)], check=True)
    sys.path.insert(0, str(ROOT / "src"))

    # import_module keeps marimo's package manager from trying to pip-install
    # ens_runner, which is a module in this repository rather than a distribution
    er = importlib.import_module("ens_runner")
    importlib.reload(er)

    REF = np.load(er.REFERENCE, allow_pickle=True)
    return REF, er, mo, np


@app.cell(hide_code=True)
def _(REF, er, mo, np):
    import matplotlib.pyplot as plt

    # marimo rescales figures to a 100-dpi reference, so a higher dpi gives
    # retina-sharp text at the same on-page size
    plt.rcParams["figure.dpi"] = 200

    def curve_axes(ax, norm, eps_max):
        """Label and frame a robustness-perturbation curve."""
        p = {"L0": "0", "L1": "1", "L2": "2", "Linf": r"\infty"}[norm]
        ax.set_xlabel(rf"perturbation budget $\varepsilon = \|\delta\|_{p}$", fontsize=11)
        ax.set_ylabel(r"robust accuracy $\rho(\varepsilon)$", fontsize=11)
        ax.set_xlim(0, eps_max)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, framealpha=0.95)

    # ---- panel A: a curve is just sorted per-sample distances -----------------
    _d = np.array([0.20, 0.35, 0.35, 0.62, 0.90, 1.40, np.inf, np.inf])

    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11.2, 4.0), constrained_layout=True)

    _xs = np.linspace(0, 1.8, 900)
    _rho = (np.where(np.isfinite(_d), _d, np.inf)[None, :] > _xs[:, None]).mean(axis=1)
    _a1.step(_xs, _rho, where="post", color="#1D4ED8", lw=2.4)
    for _v in _d[np.isfinite(_d)]:
        _a1.plot([_v], [0], marker="|", ms=11, color="#1D4ED8", clip_on=False)
    _a1.annotate("two samples share\nthis distance → double step",
                 xy=(0.35, 0.625), xytext=(0.52, 0.80), fontsize=8.5, color="0.25",
                 arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
    _a1.annotate("2 of 8 never broken →\nthe curve never reaches 0",
                 xy=(1.60, 0.255), xytext=(0.86, 0.55), fontsize=8.5, color="0.25",
                 arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
    _a1.set_title("A. Eight samples, one curve", fontsize=11, loc="left")
    _a1.set_xlabel(r"budget $\varepsilon$", fontsize=10)
    _a1.set_ylabel(r"robust accuracy $\rho(\varepsilon)$", fontsize=10)
    _a1.set_xlim(0, 1.8)
    _a1.set_ylim(0, 1.02)
    _a1.grid(alpha=0.3)

    # ---- panel B: two real defenses, one crossing -----------------------------
    _F = REF["L2/frontier"]
    _ids = list(REF["L2/ids"])
    _labels = REF["L2/labels"]
    _emax = float(REF["L2/eps_max"])
    _ia, _ib = _ids.index("C9"), _ids.index("C19")

    for _i, _c, _nm in ((_ib, "#B91C1C", f"C19 {_labels[_ib]}"),
                        (_ia, "#1D4ED8", f"C9 {_labels[_ia]}")):
        _gx, _gy = er.robustness_curve(_F[_i], _emax, n=900)
        _a2.plot(_gx, _gy, color=_c, lw=2.4, label=_nm)

    _eref = er.REF_EPS[("cifar10", "L2")]
    _a2.axvline(_eref, color="0.35", lw=1.1, ls=":")
    _a2.annotate(f"benchmark reports\nonly here ($\\varepsilon={_eref}$)",
                 xy=(_eref, 0.93), xytext=(_eref + 0.14, 0.90), fontsize=8.5,
                 color="0.25",
                 arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
    _a2.annotate("they swap here", xy=(0.745, 0.482), xytext=(1.02, 0.60),
                 fontsize=8.5, color="0.25",
                 arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
    _a2.set_title("B. Two of the models we tested, under $\\ell_2$", fontsize=11, loc="left")
    _a2.set_xlabel(r"budget $\varepsilon = \|\delta\|_2$", fontsize=10)
    _a2.set_xlim(0, 2.0)
    _a2.set_ylim(0, 1.02)
    _a2.grid(alpha=0.3)
    _a2.legend(fontsize=9, framealpha=0.95)

    mo.vstack([
        mo.md(r"""
    ## 1. What a robustness–perturbation curve is

    Run a minimum-norm attack and every sample $x$ comes back with one number: the
    smallest perturbation $d(x)$ that made the model wrong. Sort those numbers and
    you have the whole curve, because robust accuracy at budget $\varepsilon$ is just
    how many samples have not fallen yet:

    $$\rho(\varepsilon) \;=\; \frac{1}{|D|}\sum_{x \in D} \mathbb{1}\!\left[\,d(x) > \varepsilon\,\right]$$

    Every sample contributes exactly one downward step, at its own distance
    (**panel A**). Samples the attack never broke never step down, so the curve
    flattens at the fraction that survived. Fewer samples gives fewer and larger
    steps, which makes the curve coarser while leaving it correct.

    **Panel B** is why any single $\varepsilon$ is a poor summary. These are two real
    defenses from the paper's CIFAR-10 pool. At the benchmark's reference budget
    $\varepsilon = 0.5$, C19 is ahead by 11 points and would be ranked above C9. Past
    $\varepsilon \approx 0.75$ the order reverses and stays reversed for the rest of
    the range. Asking which model is "more robust" is underspecified until you name a
    budget, and naming one throws the rest of the picture away.
    """),
        _fig,
        mo.md(r"""
    ### One number: DOI

    A curve is honest, but a ranking needs a single number. Write
    $\mathrm{AUC}_{\rho}(f)$ for the area under the robustness-perturbation curve of
    a model $f$, and $f^{*}$ for the **frontier**, the best defense available: at
    every sample it takes the hardest perturbation any model we tested withstands.
    DOI is the ratio of the two areas:

    $$\mathrm{DOI}(f) \;=\;
      \frac{\mathrm{AUC}_{\rho}(f)}{\mathrm{AUC}_{\rho}(f^{*})}$$

    No model is more robust than $f^{*}$, so $\mathrm{DOI}(f) \in [0, 1]$, and it
    reaches $1$ only for a model that matches the frontier everywhere. Move the two
    sliders below to see it.
    """),
    ])
    return curve_axes, plt


@app.cell(hide_code=True)
def _(mo):
    acc_ui = mo.ui.slider(
        start=0.10, stop=1.00, step=0.05, value=0.85, show_value=True,
        label="clean accuracy, at $\\varepsilon = 0$",
    )
    slope_ui = mo.ui.slider(
        start=0.10, stop=3.00, step=0.05, value=0.60, show_value=True,
        label="slope, how fast robustness falls",
    )
    return acc_ui, slope_ui


@app.cell(hide_code=True)
def _(REF, acc_ui, curve_axes, er, mo, np, plt, slope_ui):
    _emax = float(REF["L2/eps_max"])
    _frontier = REF["L2/defense"]
    _published = REF["L2/frontier"][list(REF["L2/ids"]).index("C1")]

    # Build your model the way a real one arrives: one perturbation per sample.
    # A share of them fall at eps=0 (already misclassified), the rest are spread
    # over a fixed random draw the sliders rescale, and every distance is capped
    # by the frontier, since no model withstands more than the best defense does.
    _n = len(_frontier)
    _d = np.random.default_rng(0).weibull(1.8, _n) * (1.5 / slope_ui.value)
    _d[: int(round((1.0 - acc_ui.value) * _n))] = 0.0
    _d = np.minimum(_d, _frontier)

    _xs, _rf = er.robustness_curve(_frontier, _emax, n=600)
    _, _rp = er.robustness_curve(_published, _emax, n=600)
    _, _ry = er.robustness_curve(_d, _emax, n=600)

    _doi = er.doi(_d, _frontier, _emax)
    _doi_p = er.doi(_published, _frontier, _emax)

    _fig, _ax = plt.subplots(figsize=(7.6, 4.2), constrained_layout=True)
    _ax.fill_between(_xs, _rf, color="#B91C1C", alpha=0.06, zorder=0)
    _ax.fill_between(_xs, _ry, color="#1D4ED8", alpha=0.16, zorder=1)
    _ax.plot(_xs, _rf, color="#B91C1C", ls="--", lw=2.2, zorder=3,
             label="frontier $f^{*}$ (DOI 1.00)")
    _ax.plot(_xs, _rp, color="0.55", lw=1.8, zorder=2,
             label=f"a model we tested (DOI {_doi_p:.2f})")
    _ax.plot(_xs, _ry, color="#1D4ED8", lw=2.8, zorder=4, label="your model $f$")
    curve_axes(_ax, "L2", _emax)

    mo.vstack([
        mo.hstack([acc_ui, slope_ui], justify="start", gap=2),
        mo.md(f"## your model: DOI$(f)$ = {_doi:.2f}"),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    norm_ui = mo.ui.dropdown(
        options=["L0", "L1", "L2", "Linf"], value="L2", label="Norm"
    )
    # only 4k / 8k / 12k have precomputed reference frontiers in the .npz
    tier_ui = mo.ui.slider(
        steps=[4000, 8000, 12000], value=4000, show_value=True,
        label="Query budget (per sample)",
    )
    return norm_ui, tier_ui


@app.cell(hide_code=True)
def _(er, mo, norm_ui):
    choices = er.model_choices(norm_ui.value)

    def _tag(e):
        if e["in_pool"]:
            return (f"◆ {e['rb_name']}  [{e['threat_model']}]"
                    f"  ·  DOI {e['doi'] * 100:.1f}")
        return f"{'· cached · ' if e['cached'] else ''}{e['rb_name']}"

    # keyed by index: Engstrom2019Robustness exists under both threat models
    _opts = {_tag(e): i for i, e in enumerate(choices)}
    model_ui = mo.ui.dropdown(
        options=_opts, value=next(iter(_opts)), label="Model"
    )
    n_ui = mo.ui.slider(
        steps=[100, 200, 500, 1000], value=200, label="Samples", show_value=True
    )
    run_ui = mo.ui.run_button(label="Run evaluation", kind="success")
    return choices, model_ui, n_ui, run_ui


@app.cell(hide_code=True)
def _(choices, er, mo, model_ui, n_ui, norm_ui, plt, run_ui, tier_ui):
    spec = er.load_ensemble(norm_ui.value, tier_ui.value)

    # Group by base attack: each attack is capped at 1000 queries, so at Q=12000
    # no single attack reaches 9% of the bar and none could be labelled.
    # Grouping also gives every colour one contiguous block.
    _groups = {}
    for _c in spec["attacks"]:
        _groups.setdefault(_c.base, []).append(_c)
    _order = sorted(_groups, key=lambda b: -sum(c.queries for c in _groups[b]))
    _cmap = plt.get_cmap("tab10")
    _col = {b: _cmap(i % 10) for i, b in enumerate(_order)}

    _bar, _bx = plt.subplots(figsize=(9.6, 1.9), constrained_layout=True)
    _left, _out = 0, 0
    for _b in _order:
        _grp = sorted(_groups[_b], key=lambda c: -c.queries)
        _tot = sum(c.queries for c in _grp)
        _start = _left
        _bx.barh(0, _tot, left=_start, height=0.62, color=_col[_b],
                 edgecolor="white", lw=1.2)
        _left += _tot

        _n = len(_grp)
        _txt = f"{_b}\n{_tot} · {_n} attack{'s' if _n > 1 else ''}"
        if _tot / spec["Q"] >= 0.10:
            _bx.text(_start + _tot / 2, 0, _txt, ha="center", va="center",
                     fontsize=7.6, color="white", linespacing=1.3)
        else:  # too narrow to label inside: point at it from above, x-clamped
            _out += 1  # so the text stays inside the axes
            _mid = _start + _tot / 2
            _bx.annotate(
                _txt.replace("\n", "  "), xy=(_mid, 0.33),
                xytext=(min(max(_mid, 0.13 * spec["Q"]), 0.87 * spec["Q"]),
                        0.60 + 0.32 * (_out % 2)),
                ha="center", fontsize=7.4, color="0.3",
                arrowprops=dict(arrowstyle="-", color="0.55", lw=0.8),
            )
    _bx.set_xlim(0, spec["Q"])
    _bx.set_ylim(-0.5, 1.35)
    _bx.set_yticks([])
    _bx.set_xlabel(f"queries per sample (total {spec['used_queries']})", fontsize=9)
    for _s in ("top", "right", "left"):
        _bx.spines[_s].set_visible(False)

    _npool = sum(e["in_pool"] for e in choices)
    mo.vstack([
        mo.md(rf"""
    ## 2. Pick an ensemble and a model

    **So what if you want to evaluate the robustness of a new model?**

    You choose an ensemble and run it. An **ensemble** is a set of attacks. In our
    setup we also fix a total query budget and share it among them, where a query is
    one forward or backward pass. Unlike AutoAttack, that budget is fixed before you
    start: `{tier_ui.value}` means exactly that many passes per sample, whatever the
    defense does.

    The pool also holds the two common variants of each attack: restarting it from a
    different random point, and targeting each of the 9 other classes. Every attack
    is capped at {spec['cap_per_attack']} queries, so larger budgets add more
    variants. The bar below shows the split, one block per base attack. The ensembles
    come from the paper's greedy search, and higher budgets are supersets of lower ones.

    We evaluated **1000 samples** in the paper. Fewer samples run faster and give a
    coarser curve. Under $\ell_2$ and $\ell_\infty$ you will see the staircase from
    panel A appear in your own curve.
    """),
        mo.hstack([norm_ui, tier_ui], justify="start", gap=2),
        _bar,
        mo.md(
            f"**{norm_ui.value}, Q = {spec['Q']}**: {len(spec['attacks'])}"
            f" attacks across {len(_order)} base attacks, reported in the paper at"
            f" AOI **{spec['train_aoi']:.4f}**."
        ),
        mo.md("---"),
        mo.hstack([model_ui, n_ui, run_ui], justify="start", gap=2),
        mo.md(
            f"<small>◆ marks the **{_npool} models we evaluated** in the paper under"
            f" `{'Linf' if norm_ui.value == 'Linf' else 'L2'}` checkpoints, annotated"
            f" with the DOI we report. Pick one and your run should land on it,"
            f" which is the quickest way to convince yourself the pipeline is"
            f" faithful. The other {len(choices) - _npool} are models the paper never"
            f" saw. *cached* = already downloaded; the rest fetch on first use."
            f" A checkpoint's threat model comes from how it was trained,"
            f" independently of the norm you attack it in.</small>"
        ),
    ])
    return (spec,)


@app.cell(hide_code=True)
def _(choices, er, mo, model_ui, n_ui, norm_ui, run_ui, spec):
    mo.stop(
        not run_ui.value,
        # a plain str renders verbatim, so markdown needs an mo.md wrapper
        mo.callout(
            mo.md("Set the options above, then press **Run evaluation**."),
            kind="info",
        ),
    )

    from robustbench.utils import load_model

    entry = choices[model_ui.value]
    device = er.pick_device()

    x, y = er.load_samples(n_ui.value)
    net = load_model(
        model_name=entry["rb_name"], dataset="cifar10",
        threat_model=entry["threat_model"], model_dir=er.ensure_model_dir(),
    ).to(device).eval()
    x, y = x.to(device), y.to(device)

    with mo.status.progress_bar(
        total=len(spec["attacks"]), title="Running ensemble"
    ) as bar:
        # dist[i] = the attack frontier: smallest perturbation found for sample i
        dist, per_attack = er.run_ensemble(
            net, x, y, norm_ui.value, spec["attacks"], device,
            on_attack=lambda i, n, c, best: bar.update(
                subtitle=f"{c.label}, {c.queries} queries"
            ),
        )

    n_eval = len(x)
    return device, dist, entry, n_eval


@app.cell(hide_code=True)
def _(
    REF,
    curve_axes,
    device,
    dist,
    entry,
    er,
    mo,
    n_eval,
    norm_ui,
    np,
    plt,
    spec,
):
    _norm = norm_ui.value
    _pool = REF[f"{_norm}/frontier"]
    _defense = REF[f"{_norm}/defense"]
    _emax = float(REF[f"{_norm}/eps_max"])

    _fig, _ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    for _i in range(len(_pool)):
        _gx, _gy = er.robustness_curve(_pool[_i], _emax)
        _ax.plot(_gx, _gy, color="0.78", lw=0.9, zorder=1)
    _ax.plot([], [], color="0.78", lw=0.9, label="the 20 models we tested")

    _gx, _gy = er.robustness_curve(_defense, _emax)
    _ax.plot(_gx, _gy, color="#B91C1C", lw=2.4, ls="--", zorder=3,
             label="Defense frontier (oracle)")

    _gx, _gy = er.robustness_curve(dist, _emax)
    _ax.plot(_gx, _gy, color="#1D4ED8", lw=2.6, zorder=4,
             label=f"{entry['rb_name']} (yours)")

    _eref = er.REF_EPS.get(("cifar10", _norm))
    if _eref is not None and _eref <= _emax:
        _ax.axvline(_eref, color="0.35", lw=1.1, ls=":", zorder=2)
        _ax.annotate("a fixed-$\\varepsilon$ evaluation\nreports only this slice",
                     xy=(_eref, 0.62), xytext=(_eref + 0.07 * _emax, 0.76),
                     fontsize=8.5, color="0.25",
                     arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))

    curve_axes(_ax, _norm, _emax)

    _finite = dist[np.isfinite(dist)]
    mo.vstack([
        mo.md(rf"""
    ## 3. Your attack frontier

    Each attack ran under its own share of the budget; the ensemble result is
    the per-sample minimum over all of them,

    $$d_{{E}}(x) \;=\; \min_{{a \in E}} d_a(x),$$

    which is the **attack frontier**, the tightest estimate this pool can give for
    this model. The red dashed line is the **defense frontier**, the sample-wise
    hardest envelope over all 20 models we tested:
    $d^{{*}}_{{\text{{def}}}}(x) = \max_{{f \in M}} d_E(x; f)$. No single model achieves
    it, and it is the yardstick DOI measures against.

    To do this against your own model, outside the notebook, that is the whole API:

    ```python
    import ens_runner as er

    x, y    = er.load_samples(1000)                      # the paper's 1000 images
    spec    = er.load_ensemble("{_norm}", {spec["Q"]})   # an ensemble we report
    dist, _ = er.run_ensemble(net, x, y, "{_norm}", spec["attacks"], er.pick_device())
    score   = er.doi(dist, defense_frontier, eps_max)  # both from data/reference_cifar10.npz
    ```

    Done: **{n_eval} samples**, {len(spec["attacks"])} attacks,
    {spec["Q"]} queries/sample on `{device}`. Median perturbation
    **{np.median(_finite):.4f}** · {int((~np.isfinite(dist)).sum())} samples never
    broken · {int((dist == 0).sum())} already misclassified.
    """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(REF, dist, entry, er, mo, n_eval, norm_ui, tier_ui):
    _norm = norm_ui.value
    # denominator fixed at Q=12000, numerators read at the selected tier
    _defense = REF[f"{_norm}/defense"]
    _emax = float(REF[f"{_norm}/eps_max"])

    # compare on identical samples: the reference uses the first 1000 test images,
    # so a shorter run is scored against that same prefix
    _k = min(n_eval, _defense.shape[0])
    my_doi = er.doi(dist[:_k], _defense[:_k], _emax)

    _ids = REF[f"{_norm}/ids"]
    _labels = REF[f"{_norm}/labels"]
    _front = REF[f"{_norm}/Q{tier_ui.value}/frontier"]

    # score every model we tested on the SAME sample prefix as your run,
    # otherwise a 200-sample result would be ranked against 1000-sample ones
    _rows = [
        dict(id=str(_ids[i]), model=str(_labels[i]),
             doi=er.doi(_front[i][:_k], _defense[:_k], _emax) * 100, you=False)
        for i in range(len(_ids))
    ]

    _check = ""
    if entry["in_pool"]:
        _names = [str(s) for s in REF[f"{_norm}/models"]]
        _i = _names.index(entry["campaign_dir"])
        _pub = er.doi(_front[_i][:_k], _defense[:_k], _emax)
        _check = (
            f"\n> **Reproduction check.** This model is one we evaluated."
            f" The result we report, on the same {_k} samples and the same"
            f" Q={tier_ui.value} ensemble: **{_pub * 100:.1f}**;"
            f" your run: **{my_doi * 100:.1f}**"
            f" (difference {abs(my_doi - _pub) * 100:.1f} points).\n"
        )
        _rows = [r for r in _rows if r["id"] != str(_ids[_i])]

    _rows.append(dict(id="·", model=f"{entry['rb_name']}  (yours)",
                      doi=my_doi * 100, you=True))
    _rows.sort(key=lambda r: -r["doi"])
    _rank = next(i for i, r in enumerate(_rows) if r["you"]) + 1

    def _em(text, on):
        return f"**{text}**" if on else str(text)

    _tbl = "\n".join(
        f"| {_em(i + 1, r['you'])} | {r['id']} "
        f"| {_em(r['model'], r['you'])} | {r['doi']:.1f} |"
        for i, r in enumerate(_rows)
    )
    mo.md(
        rf"""
    ## 4. Your DOI, and where it ranks

    Your model's AUREC divided by the defense frontier's, exactly as defined in
    section 1. Two things are held fixed so the table below is a fair comparison.
    The denominator is always the **Q=12000** defense frontier, the strongest
    yardstick in the paper, which keeps scores comparable across tiers. The
    numerators are read at **the tier you selected**. A smaller budget leaves larger
    distances, which would otherwise flatter your model against numbers computed
    at 12k.

    ### {entry["rb_name"]} scores DOI = {my_doi * 100:.1f} in {_norm}, rank {_rank} of {len(_rows)}
    {"Above the defense frontier, more robust than any model in the pool."
     if my_doi > 1 else ""}
    {_check}

    | # | ID | Model | DOI |
    |---:|---|---|---:|
    {_tbl}
    """
    )
    return


@app.cell(hide_code=True)
def _(REF, curve_axes, er, mo, norm_ui, np, plt):
    _norm = norm_ui.value
    _emax = float(REF[f"{_norm}/eps_max"])
    _ids = list(REF[f"{_norm}/ids"])
    _labels = REF[f"{_norm}/labels"]
    _doi = REF[f"{_norm}/doi"]
    _F4, _F12 = REF[f"{_norm}/Q4000/frontier"], REF[f"{_norm}/Q12000/frontier"]

    _ok = [i for i in range(len(_F4)) if _doi[i] > 0.4]  # skip degenerate defenses
    _a4 = {i: er.aurec(_F4[i], _emax) for i in _ok}
    _a12 = {i: er.aurec(_F12[i], _emax) for i in _ok}
    _c4 = {i: er.robustness_curve(_F4[i], _emax, n=900)[1] for i in _ok}
    _c12 = {i: er.robustness_curve(_F12[i], _emax, n=900)[1] for i in _ok}
    _grid = er.robustness_curve(_F4[_ok[0]], _emax, n=900)[0]

    # The rule needs *pointwise* dominance, which is what makes the verdict
    # irreversible: B at 4k must lie entirely below A at 12k.  Pick the tightest
    # such pair.  Under L1 no pair qualifies, and the panel shows the other branch.
    _dom = [(float(np.max(_c12[a] - _c4[b])), a, b)
            for a in _ok for b in _ok
            if a != b and np.all(_c4[b] <= _c12[a] + 1e-12)]
    _decisive = bool(_dom)
    if _decisive:
        _gap, _A, _B = min(_dom)
    else:  # nothing dominates: show the tightest AUREC call, which visibly crosses
        _cross = [(_a12[a] - _a4[b], a, b)
                  for a in _ok for b in _ok if a != b and _a4[b] < _a12[a]]
        _gap, _A, _B = min(_cross)

    _fig, _ax = plt.subplots(figsize=(8.0, 4.4), constrained_layout=True)
    _ax.plot(_grid, _c12[_A], color="#B91C1C", lw=2.4,
             label=f"{_ids[_A]} {_labels[_A]}, 12k budget")
    _ax.plot(_grid, _c4[_B], color="#1D4ED8", lw=2.4,
             label=f"{_ids[_B]} {_labels[_B]}, 4k budget")
    _ax.plot(_grid, _c12[_B], color="#1D4ED8", lw=1.4, ls=":",
             label=f"{_ids[_B]} at 12k, only moved down")
    if _decisive:
        _ax.fill_between(_grid, _c4[_B], _c12[_A], color="#1D4ED8", alpha=0.10,
                         zorder=0)
        _j = int(np.argmax(_c12[_A] - _c4[_B]))
        _ax.annotate("never overtakes,\nso 4k is already enough",
                     xy=(_grid[_j], (_c4[_B][_j] + _c12[_A][_j]) / 2),
                     xytext=(0.40 * _emax, 0.52), fontsize=8.5, color="0.25",
                     arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))

    curve_axes(_ax, _norm, _emax)

    _shift = 100 * np.mean([abs(_a4[i] - _a12[i]) for i in _ok]) / np.mean(
        [_a12[i] for i in _ok])

    _verdict = (
        rf"""
    Both models below come from the paper's pool under **{_norm}**, and the rule
    applies. {_ids[_B]} was evaluated at 4k only, and its curve stays under
    {_ids[_A]} at 12k across the *entire* range, so the shaded gap never closes.
    More queries can only push {_ids[_B]} further down, so its ranking is already
    settled. The dotted line shows this: the full 12k budget moved {_ids[_B]} from
    AUREC {_a4[_B]:.4f} down to {_a12[_B]:.4f}, further from {_ids[_A]}'s
    {_a12[_A]:.4f}. Those 8k extra queries only confirmed the result.
    """
        if _decisive else
        rf"""
    Under **{_norm}** the rule does *not* apply, and that is worth seeing too. No
    model in this pool evaluated at 4k stays entirely below another evaluated at
    12k. The closest pair, shown below, **intersects** instead. {_ids[_B]} has the
    smaller area (AUREC {_a4[_B]:.4f} against {_a12[_A]:.4f}), but the two curves
    trade places along the range, so 4k has not settled the ranking and you resume
    the run to extend it. This is also why AUREC is a
    shortcut and never a substitute for the curve: it averages over the whole
    range and hides exactly this kind of disagreement.
    """
    )

    mo.vstack([
        mo.md(rf"""
    ### Did you need that much budget?

    Ensemble distances are *upper bounds* on the true minimum perturbation, and
    adding more queries can only shrink them. A model's curve therefore only ever
    moves **downward** as the budget grows, so it can never rise above another one.
    That gives an early stopping rule:

    > If a model's curve at **4k** already sits below another model's at **12k**,
    > evaluating it at 12k too cannot change its ranking.

    {_verdict}

    The tiers are nested, so extending a run means resuming it from where it
    stopped. And across this pool the mean AUREC shift from 4k to 12k is only
    **{_shift:.1f}%** in {_norm}. That is the paper's point: a small fixed budget
    already approximates the frontier closely.
    """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## What you just did

    You evaluated a model at a **budget fixed in advance**, obtained the **whole
    curve**, and scored it on a scale that **holds at every $\varepsilon$ at once**.

    Worth trying next:

    - **Change the norm.** A model tuned for $\ell_\infty$ often ranks very
      differently under $\ell_1$ or $\ell_0$. Sparse robustness is largely absent
      from current benchmarks, and one threat model tells you little about another.
    - **Change the tier.** Run the same model at 4k, 8k and 12k and watch how little
      the curve moves.
    - **Pick a ◆ model** and check you land on the DOI we report.

    **Caveats.** DOI is relative to *this* pool of 20 CIFAR-10 defenses. Adding
    models changes the frontier and therefore everyone's score. Running on fewer than
    1000 samples gives a coarser curve than the numbers we report. The reference
    frontier here is fixed at Q=12000, the strongest ensemble in the paper, so your
    model is always measured against the best available yardstick.

    Paper: *Adversarial Frontiers: Minimum-Norm Attack Ensembles for Robustness
    Evaluation*, <https://www.alphaxiv.org/abs/2607.19855>
    """)
    return


if __name__ == "__main__":
    app.run()
