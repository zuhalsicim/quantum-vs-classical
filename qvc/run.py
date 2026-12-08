# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Run every experiment and write the raw records to results/.

    python -m qvc.run --config configs/full.json --results results

One job is one (dataset, seed): the split, five models trained on it, and for the main datasets the shot and
noise studies on the trained quantum models. Jobs run in parallel processes; each job seeds its own random
number generators from the seed alone, so the records do not depend on the number of processes or their order.
Finished jobs are cached in .cache/ (keyed by the config), so an interrupted run picks up where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

ROOT = Path(__file__).resolve().parents[1]


def _metrics(y: npt.ArrayLike, prob: npt.ArrayLike, pred: npt.ArrayLike | None = None) -> dict[str, float]:
    from qvc import models

    prob_arr = np.asarray(prob, dtype=float)
    acc = models.accuracy(prob_arr, y) if pred is None else float(np.mean(np.asarray(pred) == np.asarray(y)))
    return {"accuracy": acc, "log_loss": models.log_loss(prob_arr, y), "brier": models.brier(prob_arr, y)}


def _offdiag(k: npt.NDArray[np.float64]) -> dict[str, float]:
    off = k[~np.eye(len(k), dtype=bool)]
    return {"mean": float(off.mean()), "std": float(off.std()), "max": float(off.max())}


def run_job(name: str, seed: int, cfg: dict[str, Any], extras: bool) -> dict[str, Any]:
    from qvc import data, kernels, models

    sp = data.split(name, cfg, seed)
    y_te = sp.y_test
    n = sp.x_train.shape[1]
    models_out: dict[str, dict[str, Any]] = {}
    rec: dict[str, Any] = {
        "dataset": name,
        "seed": seed,
        "qubits": n,
        "n_train": len(sp.y_train),
        "n_test": len(y_te),
        "models": models_out,
    }

    vqc = models.VQC(n, cfg["layers"])
    mlp = models.MLP(n, models.mlp_hidden(n, vqc.n_params))
    fitted: dict[str, tuple[Any, dict[str, Any], npt.NDArray[np.float64]]] = {}
    for m in (vqc, mlp):
        fit = models.fit_gradient_model(m, sp.x_train, sp.y_train, cfg, seed)
        p = np.asarray(m.prob(sp.x_test, fit["weights"]), dtype=np.float64)
        fitted[m.name] = (m, fit, p)
        models_out[m.name] = {
            **_metrics(y_te, p),
            "params": m.n_params,
            "lr": fit["lr"],
            "seconds": fit["seconds_select"] + fit["seconds_refit"],
            "seconds_refit": fit["seconds_refit"],
            "train_loss_curve": fit["train_loss_curve"],
        }
        if isinstance(m, models.MLP):
            models_out["mlp"]["hidden"] = m.hidden

    kern: dict[str, dict[str, Any]] = {}
    for kind in ("qk_svm", "rbf_svm"):
        r = kernels.run_kernel_model(kind, sp.x_train, sp.y_train, sp.x_test, cfg, seed)
        kern[kind] = r
        models_out[kind] = {
            **_metrics(y_te, r["prob"], r["pred"]),
            "bandwidth": r["bandwidth"],
            "C": r["C"],
            "cv_accuracy": r["cv_accuracy"],
            "seconds": r["seconds"],
        }
    r = kernels.run_logreg(sp.x_train, sp.y_train, sp.x_test, cfg, seed)
    models_out["logreg"] = {**_metrics(y_te, r["prob"], r["pred"]), "C": r["C"], "seconds": r["seconds"]}

    # how concentrated the quantum kernel is: off-diagonal training entries at bandwidth 1 and at the chosen one
    qk = kern["qk_svm"]
    rec["kernel"] = {str(bw): _offdiag(k_tr) for bw, (k_tr, _) in qk["grams"].items()}
    rec["kernel"]["chosen"] = _offdiag(qk["grams"][qk["bandwidth"]][0])

    if extras:
        rec["shots"] = shots_study(fitted["vqc"], qk, sp, cfg, seed)
        rec["noise"] = noise_study(fitted["vqc"], qk, sp, cfg, seed)
        rec["shot_training"] = shot_training_study(fitted["vqc"], sp, cfg, seed)
    return rec


def shot_training_study(
    vqc_fit: tuple[Any, dict[str, Any], npt.NDArray[np.float64]],
    sp: Any,
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """The VQC trained again from the same start with the same learning rate and steps, but with gradients from
    the parameter-shift rule on `shots` reads per circuit. Test scores use exact probabilities, so the difference to
    the exact training is the cost of training on shots alone."""
    from qvc import models

    m, fit, _ = vqc_fit
    out: dict[str, Any] = {}
    for shots in cfg["shot_training"]:
        t0 = time.perf_counter()
        w, runs = models.train_vqc_with_shots(
            m, sp.x_train, sp.y_train, fit["w0"], fit["lr"], cfg["steps"], shots, seed
        )
        prob = np.asarray(m.prob(sp.x_test, w), dtype=np.float64)
        out[str(shots)] = {**_metrics(sp.y_test, prob), "shots_total": runs, "seconds": time.perf_counter() - t0}
    return out


def shots_study(
    vqc_fit: tuple[Any, dict[str, Any], npt.NDArray[np.float64]],
    qk: dict[str, Any],
    sp: Any,
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Test predictions from a finite number of shots per circuit. The VQC keeps its trained weights; its p(y=1) on
    each test point is the fraction of 1s in `shots` reads. The kernel SVM keeps its bandwidth and C, and is refit on
    a training Gram matrix whose entries are each estimated from `shots` reads, then predicts from a test Gram
    matrix estimated the same way."""
    from qvc import kernels

    p_exact = vqc_fit[2]
    k_tr, k_te = qk["grams"][qk["bandwidth"]]
    out: dict[str, dict[str, Any]] = {"vqc": {}, "qk_svm": {}}
    for shots in cfg["shots"]:
        rng = np.random.default_rng([seed, shots, 1])
        p_hat = rng.binomial(shots, np.clip(p_exact, 0, 1)) / shots
        out["vqc"][str(shots)] = _metrics(sp.y_test, p_hat)
        rng = np.random.default_rng([seed, shots, 2])
        ktr = kernels.shot_gram_train(k_tr, shots, rng)
        kte = kernels.shot_gram_test(k_te, shots, rng)
        pred, prob = kernels.fit_svm(ktr, kte, sp.y_train, qk["C"], seed)
        out["qk_svm"][str(shots)] = {
            **_metrics(sp.y_test, prob, pred),
            "zero_share_test": float(np.mean(kte == 0)),
        }
    return out


def noise_study(
    vqc_fit: tuple[Any, dict[str, Any], npt.NDArray[np.float64]],
    qk: dict[str, Any],
    sp: Any,
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """The same trained models on circuits with a depolarizing channel after every gate (exact probabilities, no
    shots, no retraining of the VQC; the SVM is refit on the noisy training Gram matrix with the same C)."""
    from qvc import kernels, models

    model, fit, _ = vqc_fit
    if not isinstance(model, models.VQC):
        raise TypeError("gate noise is applied by VQC.prob only")
    out: dict[str, dict[str, Any]] = {"vqc": {}, "qk_svm": {}}
    for p in cfg["noise_p"]:
        prob = np.asarray(model.prob(sp.x_test, fit["weights"], p_noise=p), dtype=np.float64)
        out["vqc"][str(p)] = {**_metrics(sp.y_test, prob), "mean_abs_margin": float(np.mean(np.abs(prob - 0.5)))}
        ktr, kte = kernels.noisy_grams(sp.x_train, sp.x_test, qk["bandwidth"], cfg["iqp_repeats"], p)
        pred, prob = kernels.fit_svm(ktr, kte, sp.y_train, qk["C"], seed)
        out["qk_svm"][str(p)] = {
            **_metrics(sp.y_test, prob, pred),
            "diag_mean": float(np.mean(np.diag(ktr))),
            "offdiag_mean": _offdiag(ktr)["mean"],
        }
    return out


def _job(args: tuple[str, int, dict[str, Any], bool, str]) -> dict[str, Any]:
    name, seed, cfg, extras, cache = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    path = Path(cache) / f"{name}__{seed}.json"
    if path.exists():
        cached: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return cached
    t0 = time.perf_counter()
    rec = run_job(name, seed, cfg, extras)
    rec["job_seconds"] = time.perf_counter() - t0
    path.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def environment() -> dict[str, Any]:
    import pennylane
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "pennylane": pennylane.__version__,
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "full.json"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args(argv)

    cfg_text = Path(args.config).read_text(encoding="utf-8")
    cfg = json.loads(cfg_text)
    key = hashlib.sha256(cfg_text.encode()).hexdigest()[:12]
    cache = ROOT / ".cache" / key
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)

    jobs = []
    names = list(dict.fromkeys(cfg["main_datasets"] + cfg["scaling_datasets"]))
    for name in names:
        for seed in range(cfg["seeds"]):
            jobs.append((name, seed, cfg, name in cfg["main_datasets"], str(cache)))
    # slow jobs first so the pool stays busy
    jobs.sort(key=lambda j: (-int(j[0].rsplit("_", 1)[-1]) if j[0][-1].isdigit() else 0, not j[3]))

    t0 = time.perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            records.append(rec)
            print(f"[{i}/{len(jobs)}] {rec['dataset']} seed {rec['seed']} {rec.get('job_seconds', 0):.0f}s", flush=True)
    records.sort(key=lambda r: (names.index(r["dataset"]), r["seed"]))

    (out / "runs.json").write_text(json.dumps({"config": cfg, "records": records}, indent=1), encoding="utf-8")
    env = environment()
    env["wall_seconds"] = time.perf_counter() - t0
    env["workers"] = args.workers
    (out / "environment.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    print(f"wrote {out / 'runs.json'} ({len(records)} records)")

    from qvc import summary

    summary.main(["--results", str(out)])


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
