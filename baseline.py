from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_CLASSES = 50
N_CHANNELS = 306
N_TIMES = 250 



def bin_features(x: np.ndarray, n_bins: int) -> np.ndarray:
    """(B, 306, 250) -> (B, 306 * n_bins): среднее сигнала в каждом временном бине."""
    b, c, t = x.shape
    t_use = (t // n_bins) * n_bins
    x = x[:, :, :t_use].reshape(b, c, n_bins, t_use // n_bins).mean(axis=3)
    return x.reshape(b, c * n_bins).astype(np.float32)


def balanced_topk_accuracy(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Официальная метрика: средний по классам recall@k (по классам, что есть в labels)."""
    topk = np.argsort(-probs, axis=1)[:, :k]
    hit = (topk == labels[:, None]).any(axis=1)
    recalls = [hit[labels == c].mean() for c in np.unique(labels)]
    return float(np.mean(recalls))


def full_proba(clf, X: np.ndarray) -> np.ndarray:
    """predict_proba -> (N, 50); у слов, которых не было в train, вероятность 0."""
    p = clf.predict_proba(X)
    out = np.zeros((X.shape[0], N_CLASSES), dtype=np.float64)
    out[:, clf.classes_] = p
    return out


def make_model(n_components: int, C: float):
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=n_components, random_state=0),
        LogisticRegression(C=C, class_weight="balanced", max_iter=2000),
    )



def normalize_word(w) -> str:
    return str(w).strip().lower().replace("’", "'")


class ChannelStats:
    """Копит среднее и std каждого канала по окнам одного субъекта (без меток)."""
    def __init__(self):
        self.s = 0.0; self.ss = 0.0; self.n = 0
    def add(self, x: np.ndarray):                     # x: (B, 306, T), сырые значения
        x = x.astype(np.float64)
        self.s = self.s + x.sum(axis=(0, 2))
        self.ss = self.ss + (x ** 2).sum(axis=(0, 2))
        self.n += x.shape[0] * x.shape[2]
    def mean_std(self):
        mu = self.s / self.n
        return mu, np.sqrt(np.maximum(self.ss / self.n - mu ** 2, 1e-30))


def normalize_binned(raw_bins: np.ndarray, mu: np.ndarray, sd: np.ndarray, n_bins: int) -> np.ndarray:
    """z-score уже усреднённых бинов. Усреднение линейно, поэтому это то же самое,
    что нормализовать сигнал, а потом усреднить: (mean(x) - mu) / sd."""
    f = raw_bins.reshape(-1, N_CHANNELS, n_bins).astype(np.float64)
    f = (f - mu[None, :, None]) / sd[None, :, None]
    return f.reshape(-1, N_CHANNELS * n_bins).astype(np.float32)


def load_subject_features(subject: int, partition: str, args, vocab_to_id):
    """Признаки и метки одного субъекта.

    Нормализация делается ТОЧНО ТАК ЖЕ, как для holdout: среднее и std каналов
    считаются по окнам слов этого субъекта в этом сплите (функция ChannelStats).
    """
    from torch.utils.data import DataLoader, Subset
    from pnpl.datasets import LibriBrain100Word

    base = LibriBrain100Word(
        data_path=str(args.data_dir / "LibriBrain100"),
        partition=partition, subjects=subject,
        corpus="sherlock",  # broad-субъекты 1–32 слушали только Sherlock
        tmin=0.0, tmax=1.0, standardize=False, preload_files=False,
    )
    keep, labels = [], []
    for i, s in enumerate(base.samples):  # s[5] — строка слова
        vid = vocab_to_id.get(normalize_word(s[5]))
        if vid is not None:
            keep.append(i)
            labels.append(vid)
    if not keep:
        return None, None
    loader = DataLoader(Subset(base, keep), batch_size=256, shuffle=False,
                        num_workers=args.workers)
    stats, raw = ChannelStats(), []
    for x, _ in loader:
        x = x.numpy()
        stats.add(x)
        raw.append(bin_features(x, args.bins))
    mu, sd = stats.mean_std()
    return normalize_binned(np.concatenate(raw), mu, sd, args.bins), np.asarray(labels)


def load_split(partition: str, args, vocab_to_id):
    Xs, ys = [], []
    for s in args.subjects:
        t0 = time.time()
        try:
            X, y = load_subject_features(s, partition, args, vocab_to_id)
        except Exception as e:  # у некоторых субъектов может не быть сплита
            print(f"  subj {s:2d} {partition}: пропуск ({e})")
            continue
        if X is None:
            continue
        Xs.append(X); ys.append(y)
        print(f"  subj {s:2d} {partition:10s}: {len(y):5d} примеров ({time.time() - t0:.0f} с)")
    if not Xs:
        raise SystemExit(f"Ни один субъект не загрузился для сплита '{partition}'. "
                         "Смотри причины пропуска выше.")
    return np.concatenate(Xs), np.concatenate(ys)


def holdout_features(args):
    """Признаки holdout с той же нормализацией по субъекту, что при обучении.
    Возвращает (X, holdout)."""
    from pnpl.competition import LibriBrainCompetitionHoldout

    holdout = LibriBrainCompetitionHoldout(track="broad", data_path=str(args.data_dir / "holdout"))
    print("Holdout:", holdout.counts())
    stats, raw, subj_all = {}, [], []
    for meg, metas in holdout.iter_windows(batch_size=256):
        subj = np.array([m["subject"] for m in metas])
        for s in np.unique(subj):
            stats.setdefault(s, ChannelStats()).add(meg[subj == s])
        raw.append(bin_features(meg, args.bins))
        subj_all.append(subj)
    raw, subj_all = np.concatenate(raw), np.concatenate(subj_all)
    X = np.empty_like(raw)
    for s, st in stats.items():
        mu, sd = st.mean_std()
        X[subj_all == s] = normalize_binned(raw[subj_all == s], mu, sd, args.bins)
    return X, holdout


def write_kaggle_csv(probs: np.ndarray, holdout, path: Path) -> Path:
    from pnpl.competition import write_submission
    assert probs.shape == (len(holdout), N_CLASSES)
    # Moses-50 — вторичный словарь, на рейтинг не влияет. Kaggle ждёт эти столбцы,
    # поэтому заполняем их равномерным распределением (честное «не знаю»).
    moses = np.full((len(holdout), N_CLASSES), 1.0 / N_CLASSES)
    write_submission(str(path), indices=holdout.indices, primary_probs=probs,
                     secondary_probs=moses)
    print(f"Строк в сабмите: {len(holdout)} (в примере организаторов: 37439)")
    return path


def predict_holdout(clf, args) -> Path:
    X, holdout = holdout_features(args)
    return write_kaggle_csv(full_proba(clf, X), holdout, args.out_dir / "submission_broad.csv")



def synthetic_data(n: int, rng: np.random.Generator, templates: np.ndarray):
    """Шум + слабый «вызванный ответ», свой для каждого слова."""
    y = rng.integers(0, N_CLASSES, n)
    x = rng.standard_normal((n, N_CHANNELS, N_TIMES)).astype(np.float32)
    x += 0.03 * templates[y]
    return x, y



def parse_subjects(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", type=parse_subjects, default=parse_subjects("1-8"),
                   help="broad-субъекты для обучения, напр. 1-8 или 1-32 (по умолч. 1-8)")
    p.add_argument("--bins", type=int, default=10, help="число временных бинов (по умолч. 10 = по 100 мс)")
    p.add_argument("--pca", type=int, default=256, help="число компонент PCA")
    p.add_argument("--C", type=float, default=0.01, help="сила регуляризации логрегрессии (меньше = сильнее)")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--workers", type=int, default=0,
                   help="процессы загрузки; 0 = в основном процессе (нужно на Mac/Windows)")
    p.add_argument("--submit", action="store_true", help="сделать CSV для Kaggle по holdout")
    p.add_argument("--synthetic", action="store_true", help="проверка на синтетике, без скачивания")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.synthetic:
        rng = np.random.default_rng(0)
        templates = rng.standard_normal((N_CLASSES, N_CHANNELS, N_TIMES)).astype(np.float32)
        x_tr, y_tr = synthetic_data(3000, rng, templates)
        x_te, y_te = synthetic_data(1000, rng, templates)
        X_tr, X_te = bin_features(x_tr, args.bins), bin_features(x_te, args.bins)
    else:
        from pnpl.competition import load_vocabulary
        vocab_to_id = {normalize_word(w): i for i, w in enumerate(load_vocabulary("primary"))}
        print("Загрузка train (сплит validation):")
        X_tr, y_tr = load_split("validation", args, vocab_to_id)
        print("Загрузка test:")
        X_te, y_te = load_split("test", args, vocab_to_id)

    print(f"Признаки: train {X_tr.shape}, test {X_te.shape}")
    clf = make_model(min(args.pca, X_tr.shape[0] - 1, X_tr.shape[1]), args.C)
    clf.fit(X_tr, y_tr)

    probs = full_proba(clf, X_te)
    res = {
        "mode": "synthetic" if args.synthetic else "real",
        "subjects": args.subjects, "bins": args.bins, "pca": args.pca, "C": args.C,
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "test_bacc10": balanced_topk_accuracy(probs, y_te, 10),
        "test_bacc1": balanced_topk_accuracy(probs, y_te, 1),
        "chance_bacc10": 0.20, "chance_bacc1": 0.02,
    }
    print(f"\nTest BAcc@10 = {res['test_bacc10']:.3f}  (случайно ≈ 0.200)")
    print(f"Test BAcc@1  = {res['test_bacc1']:.3f}  (случайно ≈ 0.020)")

    if args.submit and not args.synthetic:
        res["submission"] = str(predict_holdout(clf, args))
        print("Сабмит:", res["submission"])

    res["minutes"] = round((time.time() - t0) / 60, 1)
    out = args.out_dir / f"metrics_{res['mode']}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("Метрики сохранены:", out)


if __name__ == "__main__":
    main()