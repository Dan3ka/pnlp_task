from __future__ import annotations

import argparse
import csv
import itertools
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import baseline as B

CACHE_BINS = 50  # 250 отсчётов / 50 = по 5 отсчётов (20 мс) в бине
ALLOWED_BINS = (1, 2, 5, 10, 25, 50)


# ----------------------------------------------------------------------------
# Кэш
# ----------------------------------------------------------------------------

def cache_path(args, name: str) -> Path:
    return args.cache_dir / f"{name}.npz"


def build_cache(args):
    from pnpl.competition import load_vocabulary

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    vocab_to_id = {B.normalize_word(w): i for i, w in enumerate(load_vocabulary("primary"))}
    load_args = argparse.Namespace(data_dir=args.data_dir, bins=CACHE_BINS, workers=args.workers)

    for split in ("validation", "test"):
        Xs, ys, ss = [], [], []
        for subj in args.subjects:
            t0 = time.time()
            try:
                X, y = B.load_subject_features(subj, split, load_args, vocab_to_id)
            except Exception as e:
                print(f"  subj {subj:2d} {split}: пропуск ({e})")
                continue
            if X is None:
                continue
            Xs.append(X.astype(np.float16)); ys.append(y); ss.append(np.full(len(y), subj))
            print(f"  subj {subj:2d} {split:10s}: {len(y):5d} примеров ({time.time() - t0:.0f} с)")
        np.savez(cache_path(args, split), X=np.concatenate(Xs), y=np.concatenate(ys),
                 subject=np.concatenate(ss))
        print(f"Сохранено: {cache_path(args, split)}")

    X, holdout = B.holdout_features(load_args)
    np.savez(cache_path(args, "holdout"), X=X.astype(np.float16), indices=holdout.indices)
    print(f"Сохранено: {cache_path(args, 'holdout')}")


def load_cached(args, name: str):
    p = cache_path(args, name)
    if not p.exists():
        raise SystemExit(f"Нет кэша {p}. Сначала: python experiments.py cache --subjects 1-32")
    return dict(np.load(p))


def coarsen(X16: np.ndarray, bins: int) -> np.ndarray:
    """(N, 306*50) -> (N, 306*bins): усредняем соседние 20-мс бины."""
    if bins not in ALLOWED_BINS:
        raise SystemExit(f"bins должно быть одним из {ALLOWED_BINS}")
    n = X16.shape[0]
    X = X16.reshape(n, B.N_CHANNELS, bins, CACHE_BINS // bins).astype(np.float32).mean(axis=3)
    return X.reshape(n, B.N_CHANNELS * bins)


# ----------------------------------------------------------------------------
# Модели
# ----------------------------------------------------------------------------

def make_model(kind: str, pca: int, C: float):
    steps = [StandardScaler()]
    if pca > 0:
        steps.append(PCA(n_components=pca, random_state=0))
    if kind == "logreg":
        steps.append(LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
    elif kind == "lda":
        # shrinkage LDA: устойчива, когда признаков много, а примеров мало
        steps.append(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                                priors=np.full(B.N_CLASSES, 1 / B.N_CLASSES)))
    else:
        raise SystemExit(f"Неизвестная модель: {kind}")
    return make_pipeline(*steps)


def log_result(args, row: dict):
    path = args.out_dir / "experiments.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr, te = load_cached(args, "validation"), load_cached(args, "test")
    rng = np.random.default_rng(0)
    configs = []
    for bins, model in itertools.product(args.bins, args.models):
        if model == "logreg":
            configs += [(bins, model, p, c) for p, c in itertools.product(args.pca, args.C)]
        else:  # у LDA нет параметра C
            configs += [(bins, model, p, None) for p in args.pca]

    print(f"Конфигураций: {len(configs)}; train {len(tr['y'])}, test {len(te['y'])}")
    for bins, model, pca, C in configs:
        t0 = time.time()
        X_tr, X_te = coarsen(tr["X"], bins), coarsen(te["X"], bins)
        y_tr = rng.permutation(tr["y"]) if args.shuffle_labels else tr["y"]
        n_comp = min(pca, X_tr.shape[1], X_tr.shape[0] - 1)
        clf = make_model(model, n_comp, C if C is not None else 1.0).fit(X_tr, y_tr)
        probs = B.full_proba(clf, X_te)
        row = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "bins": bins, "model": model, "pca": n_comp, "C": C if C is not None else "",
            "shuffled_labels": args.shuffle_labels,
            "test_bacc10": round(B.balanced_topk_accuracy(probs, te["y"], 10), 4),
            "test_bacc1": round(B.balanced_topk_accuracy(probs, te["y"], 1), 4),
            "seconds": round(time.time() - t0),
        }
        log_result(args, row)
        print(f"bins={bins:2d} {model:6s} pca={n_comp:4d} C={row['C']!s:6s} -> "
              f"BAcc@10 {row['test_bacc10']:.4f} | BAcc@1 {row['test_bacc1']:.4f} ({row['seconds']} с)")
    print(f"\nВсе результаты: {args.out_dir / 'experiments.csv'}")


def submit(args):
    from pnpl.competition import LibriBrainCompetitionHoldout

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr, te, ho = (load_cached(args, n) for n in ("validation", "test", "holdout"))
    X = np.concatenate([coarsen(tr["X"], args.bins), coarsen(te["X"], args.bins)])
    y = np.concatenate([tr["y"], te["y"]])
    print(f"Обучение на validation + test: {len(y)} примеров")
    clf = make_model(args.model, min(args.pca, X.shape[1]), args.C).fit(X, y)

    holdout = LibriBrainCompetitionHoldout(track="broad", data_path=str(args.data_dir / "holdout"))
    assert np.array_equal(holdout.indices, ho["indices"]), "кэш holdout не совпадает с порядком строк"
    probs = B.full_proba(clf, coarsen(ho["X"], args.bins))
    name = f"submission_{args.model}_bins{args.bins}_pca{args.pca}_C{args.C}.csv"
    print("Сабмит:", B.write_kaggle_csv(probs, holdout, args.out_dir / name))


# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["cache", "run", "submit"])
    p.add_argument("--subjects", type=B.parse_subjects, default=B.parse_subjects("1-32"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--workers", type=int, default=0)
    # для run — списки, для submit — одно значение
    p.add_argument("--bins", type=int, nargs="+", default=[5, 10, 25])
    p.add_argument("--models", nargs="+", default=["logreg", "lda"])
    p.add_argument("--pca", type=int, nargs="+", default=[128, 256, 512])
    p.add_argument("--C", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    p.add_argument("--shuffle-labels", action="store_true", help="контроль: перемешать метки train")
    p.add_argument("--model", default="logreg", help="для submit: logreg или lda")
    args = p.parse_args()

    if args.command == "cache":
        build_cache(args)
    elif args.command == "run":
        run(args)
    else:
        args.bins, args.pca, args.C = args.bins[0], args.pca[0], args.C[0]
        submit(args)


if __name__ == "__main__":
    main()