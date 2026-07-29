"""Minimal ensemble runner for the Adversarial Frontiers tutorial.

An *ensemble* is a set of attacks.  Here we also fix a total query budget Q and
share it among them, as an integer number of queries per attack.  Each attack is
a base attack plus its variant:

    <base>            untargeted, first seed          (e.g. "alma")
    <base>_rstN       untargeted, N-th random restart (e.g. "pdgd_rst4")
    <base>_topK       targeted at the K-th ranked class ("fmn_top3")

Running an ensemble means: run every attack capped at its own per-sample query
budget, then keep the element-wise minimum perturbation norm over all of them.  That per-sample minimum is the *attack frontier* for the model.

The query budget is enforced by `BenchModel(num_max_propagations=q)`, which
counts forward + backward propagations **per sample** and stops querying a
sample once it exhausts its allowance.  This is why the query budget is a real
compute contract rather than a step count.

Everything here is deliberately small: this file is meant to be read.
"""

from __future__ import annotations

import json
import random
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

# this file lives in src/, the bundle's assets sit next to src/
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _pick(env_var: str, default: Path) -> Path:
    """Bundle-relative default, overridable with an environment variable."""
    import os

    return Path(os.environ[env_var]) if os.environ.get(env_var) else default


# the trimmed attack packages sit next to this file and supply the attacks
# plus the query-counting model wrapper
MINBENCH = _pick("AF_MINBENCH", HERE)
if str(MINBENCH) not in sys.path:
    sys.path.insert(0, str(MINBENCH))

from adv_lib.utils.attack_utils import _default_metrics  # noqa: E402
from attacks.registry import create_attack  # noqa: E402
from models.wrappers import BenchModel  # noqa: E402

ENSEMBLE_DIR = _pick("AF_ENSEMBLES", ROOT / "ensembles")

# data/ holds both packed archives: cifar10_eval_1000.npz (the 1000 CIFAR-10 test
# images every published campaign evaluated, uint8 so the bundle stays small and
# needs no download) and reference_cifar10.npz (the published results).  It also
# doubles as the download target if torchvision ever has to fetch CIFAR-10.
DATA_DIR = str(_pick("AF_DATA", ROOT / "data"))
SAMPLES = _pick("AF_SAMPLES", Path(DATA_DIR) / "cifar10_eval_1000.npz")
REFERENCE = _pick("AF_REFERENCE", Path(DATA_DIR) / "reference_cifar10.npz")
MODEL_DIR = str(_pick("AF_MODELS", ROOT / "models"))

SEED = 42
NORM_KEY = {"L0": "l0", "L1": "l1", "L2": "l2", "Linf": "linf"}

# Reference epsilon per (dataset, norm) -- the single budget a classic
# fixed-epsilon evaluation would report.  Used only to draw the "one point"
# marker on the curve.
REF_EPS = {
    ("cifar10", "L0"): 12.0,
    ("cifar10", "L1"): 12.0,
    ("cifar10", "L2"): 0.5,
    ("cifar10", "Linf"): 8 / 255,
}


# --------------------------------------------------------------------------
# evaluation samples
# --------------------------------------------------------------------------
def load_samples(n: int):
    """First `n` CIFAR-10 test images, exactly as the campaigns used them.

    Reads the packed subset when present.  ToTensor() is uint8/255, so the
    uint8 round-trip is lossless and this is bit-identical to
    robustbench.data.load_cifar10(n_examples=n) on the same prefix.
    """
    if SAMPLES.exists():
        d = np.load(SAMPLES)
        if n <= len(d["y"]):
            x = torch.from_numpy(d["x"][:n]).float().div_(255.0)
            return x, torch.from_numpy(d["y"][:n])

    from robustbench.data import load_cifar10  # falls back to a full download

    return load_cifar10(n_examples=n, data_dir=DATA_DIR)


# --------------------------------------------------------------------------
# ensembles
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Attack:
    """One attack plus the queries it is allowed to spend."""

    name: str
    base: str
    kind: str  # "main" | "rst" | "top"
    index: int  # restart seed or target rank, as published; 0 for "main"
    queries: int
    slot: int = 0  # display only: restarts numbered 1..n within a base attack

    @property
    def label(self) -> str:
        if self.kind == "rst":
            return f"{self.base} (restart {self.slot or self.index})"
        if self.kind == "top":
            return f"{self.base} (targeted, rank {self.index})"
        return self.base


def parse_attack(name: str, queries: int) -> Attack:
    m = re.match(r"^(?P<base>.+)_(?P<kind>rst|top)(?P<idx>\d+)$", name)
    if m:
        return Attack(name, m["base"], m["kind"], int(m["idx"]), queries)
    return Attack(name, name, "main", 0, queries)


def load_ensemble(norm: str, Q: int, ensemble_dir: Path | None = None) -> dict:
    """Load a shipped ensemble, e.g. norm='L2', Q=4000.

    `spec["queries"]` keeps the raw name -> queries mapping from the JSON;
    `spec["attacks"]` is that mapping parsed into Attack objects.
    """
    path = (ensemble_dir or ENSEMBLE_DIR) / f"{norm}_Q{Q}.json"
    spec = json.loads(path.read_text())
    spec["queries"] = dict(spec["attacks"])
    attacks = [parse_attack(n, q) for n, q in spec["queries"].items()]

    # number restarts 1..n in the order they appear, so a reader sees
    # "restart 1, 2, 3" instead of the published seed indices
    seen: dict[str, int] = {}
    for i, a in enumerate(attacks):
        if a.kind == "rst":
            seen[a.base] = seen.get(a.base, 0) + 1
            attacks[i] = replace(a, slot=seen[a.base])
    spec["attacks"] = attacks
    return spec


def available_tiers(ensemble_dir: Path | None = None) -> list[int]:
    d = ensemble_dir or ENSEMBLE_DIR
    return sorted({int(p.stem.split("_Q")[1]) for p in d.glob("*_Q*.json")})


# --------------------------------------------------------------------------
# model choices
# --------------------------------------------------------------------------
_MAPPING = _pick("AF_MAPPING", Path(DATA_DIR) / "model_id_mapping.json")


def pool_dirs() -> set[str]:
    """Campaign dirs of the CIFAR-10 defenses actually evaluated in the paper.

    Excludes entries flagged `in_pool: no` -- the undefended `Standard` baseline
    is in the mapping for reference but is not part of the 20-model pool.
    """
    entries = json.loads(_MAPPING.read_text())["cifar"].values()
    return {
        v["campaign_dir"]
        for v in entries
        if str(v.get("in_pool", "yes")).lower() not in ("no", "false", "0")
    }


def campaign_threat_model(campaign_dir: str) -> str:
    """RobustBench threat model a campaign dir was loaded under.

    A `_L2` suffix marks the L2-trained checkpoint; everything else is the Linf
    one.  This is how the pool distinguishes `Engstrom2019Robustness` from
    `Engstrom2019Robustness_L2` -- two different models that both appear in the
    L0/L1/L2 results.  The threat model comes from the *checkpoint*, not from the
    norm being attacked.
    """
    return "L2" if campaign_dir.endswith("_L2") else "Linf"


def campaign_to_rb(campaign_dir: str) -> str:
    """RobustBench model name for a campaign dir (drops the disambiguating suffix)."""
    return re.sub(r"_L2$", "", campaign_dir)


def model_choices(norm: str) -> list[dict]:
    """Models offered for `norm`, pool ones first.

    Entry: {rb_name, campaign_dir, threat_model, in_pool, cached, doi}.
    Pool models carry the published DOI for this norm so a run can be checked
    against it; `doi` is None for models the paper never evaluated.
    """
    from robustbench.model_zoo import model_dicts
    from robustbench.model_zoo.enums import BenchmarkDataset, ThreatModel

    zoos = {
        tm.value: set(model_dicts[BenchmarkDataset.cifar_10][tm])
        for tm in (ThreatModel.L2, ThreatModel.Linf)
    }

    def _cached(name, tm):
        return (Path(MODEL_DIR) / "cifar10" / tm / f"{name}.pt").exists()

    ref = np.load(REFERENCE, allow_pickle=True)
    published = {
        str(m): float(d)
        for m, d in zip(ref[f"{norm}/models"], ref[f"{norm}/doi"])
    }

    out = []
    for cdir in sorted(pool_dirs()):
        tm, rb = campaign_threat_model(cdir), campaign_to_rb(cdir)
        if rb in zoos[tm] and cdir in published:
            out.append(dict(rb_name=rb, campaign_dir=cdir, threat_model=tm,
                            in_pool=True, cached=_cached(rb, tm),
                            doi=published[cdir]))

    # new models: the zoo matching this norm's natural threat model
    tm_new = "Linf" if norm == "Linf" else "L2"
    taken = {(e["rb_name"], e["threat_model"]) for e in out}
    for name in sorted(zoos[tm_new]):
        if (name, tm_new) not in taken:
            out.append(dict(rb_name=name, campaign_dir=None, threat_model=tm_new,
                            in_pool=False, cached=_cached(name, tm_new), doi=None))

    return sorted(out, key=lambda e: (not e["in_pool"], not e["cached"], e["rb_name"]))


# --------------------------------------------------------------------------
# execution
# --------------------------------------------------------------------------
def ensure_model_dir() -> str:
    """RobustBench downloads into MODEL_DIR, which must already exist."""
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    return MODEL_DIR


def pick_device() -> str:
    """Best available device: CUDA, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _targets_for_rank(model, x: torch.Tensor, rank: int) -> torch.Tensor:
    """K-th most likely class, excluding the predicted one (campaign convention)."""
    with torch.no_grad():
        order = model(x).argsort(dim=1, descending=True)
    return order[:, 1 : rank + 1][:, rank - 1]


def run_attack(base_model, x, y, norm: str, atk: Attack, device: str) -> np.ndarray:
    """Run one attack under its query cap; return per-sample min distance."""
    bench = BenchModel(base_model, num_max_propagations=atk.queries).to(device)
    bench.eval()

    # restarts use a fresh seed and random init; the first run is deterministic
    _set_seed(SEED + (atk.index if atk.kind == "rst" else 0))
    random_init = atk.kind == "rst"

    targets = _targets_for_rank(bench, x, atk.index) if atk.kind == "top" else None
    # One optimisation step costs two propagations (forward + backward), so a
    # budget of q queries buys q/2 steps.  Passing steps=q instead lets the attack
    # plan a schedule it cannot afford and get cut off mid-anneal -- markedly
    # weaker.  Validated: this reproduces the published DOI for a pool model to
    # 0.04 points (Addepalli2021Towards_RN18, L2 Q=12000, n=200).
    #
    # A defensible alternative is a constant steps=cap/2, since the published
    # trajectories are checkpoints inside one full-length run.  It is untested
    # here; q/2 is what the 0.04-point agreement was measured with, so it stands.
    attack = create_attack(
        atk.base, bench, norm=norm,
        steps=max(1, atk.queries // 2), random_init=random_init,
    )

    bench.start_tracking(
        x, y,
        targeted=False,
        tracking_metric=_default_metrics[NORM_KEY[norm]],
        tracking_model_norm=NORM_KEY[norm],
        targets=targets,
    )
    try:
        if targets is not None:
            attack(x, y, targets=targets, targeted=True)
        else:
            attack(x, y, random_init=random_init)
    except Exception as exc:  # an attack that fails contributes nothing
        print(f"  ! {atk.name} failed: {type(exc).__name__}: {exc}")
    finally:
        bench.end_tracking()

    return bench.min_dist[NORM_KEY[norm]].detach().cpu().numpy()


def run_ensemble(base_model, x, y, norm: str, attacks, device: str, on_attack=None):
    """Run every attack and reduce with the per-sample minimum.

    Returns (best, per_attack) where `best` is the attack frontier: the smallest
    perturbation any attack in the ensemble found, for each sample.
    """
    best = np.full(len(x), np.inf)
    per_attack = {}
    for i, atk in enumerate(attacks):
        d = run_attack(base_model, x, y, norm, atk, device)
        per_attack[atk.name] = d
        best = np.minimum(best, d)
        if on_attack is not None:
            on_attack(i + 1, len(attacks), atk, best)
    return best, per_attack


# --------------------------------------------------------------------------
# curve, AUREC, DOI
# --------------------------------------------------------------------------
def robustness_curve(d: np.ndarray, eps_max: float, n: int = 300):
    """Robust accuracy as a function of the perturbation budget."""
    d = np.where(np.isfinite(d), d, np.inf)
    xs = np.linspace(0.0, eps_max, n)
    return xs, (d[None, :] > xs[:, None]).mean(axis=1)


def aurec(d: np.ndarray, eps_max: float) -> float:
    """Area under the robustness curve, clipped at eps_max."""
    d = np.where(np.isfinite(d), d, eps_max)
    return float(np.clip(d, 0.0, eps_max).mean())


def doi(d: np.ndarray, defense_frontier: np.ndarray, eps_max: float) -> float:
    """Defense Optimality Index: AUREC(model) / AUREC(defense frontier).

    The defense frontier is the per-sample hardest envelope over the published
    pool, so DOI is an epsilon-independent score in [0, 1] for pool models.
    A new model can exceed 1.0 -- that means it is more robust than every
    published defense on this frontier.
    """
    ref = aurec(defense_frontier, eps_max)
    return float(aurec(d, eps_max) / ref) if ref > 0 else 0.0
