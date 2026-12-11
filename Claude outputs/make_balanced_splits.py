"""Build session-grouped CV folds with balanced classes.

Every test fold and every validation set holds both classes at >= MIN_SHARE.
Clips of one session never cross train / val / test.

Usage:
    python make_balanced_splits.py --clips data/clips.csv --out splits_v2.json \
        --label-col label --group-col session --exclude-col locked

clips.csv needs: rel_path, a 0/1 label column, a session (group) column,
and optionally a column that is 1 for the locked stress-test clips (excluded here).
"""
import argparse, json
import numpy as np
import pandas as pd

K = 5            # folds
N_VAL_GROUPS = 2 # sessions held out for validation inside each training fold
MIN_SHARE = 0.30 # minimum share of each class in a test fold / val set
TRIES = 200_000


def fold_score(assign, g_pos, g_neg, k):
    """Worst-case minority share over the k test folds, plus size balance."""
    pos = np.bincount(assign, weights=g_pos, minlength=k)
    neg = np.bincount(assign, weights=g_neg, minlength=k)
    tot = pos + neg
    if (tot == 0).any():
        return -1, None
    minority = np.minimum(pos, neg) / tot
    size_spread = tot.std() / tot.mean()
    return minority.min() - 0.5 * size_spread, (pos, neg)


def pick_val_groups(train_groups, g_pos, g_neg, rng, n=N_VAL_GROUPS):
    """Choose n training sessions whose union contains both classes, near 50/50."""
    best, best_s = None, -1
    for _ in range(5000):
        cand = rng.choice(train_groups, size=n, replace=False)
        p, q = g_pos[cand].sum(), g_neg[cand].sum()
        if p == 0 or q == 0:
            continue
        s = min(p, q) / (p + q)
        if s > best_s:
            best, best_s = cand, s
    return best, best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--group-col", default="session")
    ap.add_argument("--exclude-col", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_csv(a.clips)
    if a.exclude_col and a.exclude_col in df:
        df = df[df[a.exclude_col] != 1].reset_index(drop=True)

    groups = df[a.group_col].astype(str)
    names = np.array(sorted(groups.unique()))
    gi = groups.map({g: i for i, g in enumerate(names)}).to_numpy()
    y = df[a.label_col].to_numpy().astype(int)
    g_pos = np.bincount(gi, weights=y, minlength=len(names))
    g_neg = np.bincount(gi, weights=1 - y, minlength=len(names))

    mixed = ((g_pos > 0) & (g_neg > 0)).sum()
    print(f"{len(df)} clips, {len(names)} sessions ({mixed} contain both classes)")

    rng = np.random.default_rng(a.seed)
    best, best_s, best_counts = None, -9, None
    for _ in range(TRIES):
        assign = rng.integers(0, K, size=len(names))
        s, counts = fold_score(assign, g_pos, g_neg, K)
        if s > best_s:
            best, best_s, best_counts = assign.copy(), s, counts

    pos, neg = best_counts
    folds = []
    ok = True
    for k in range(K):
        test_g = names[best == k]
        train_g = np.where(best != k)[0]
        val_idx, val_share = pick_val_groups(train_g, g_pos, g_neg, rng)
        val_g = names[val_idx]
        share = min(pos[k], neg[k]) / (pos[k] + neg[k])
        flag = "OK " if share >= MIN_SHARE and val_share >= MIN_SHARE else "LOW"
        ok &= flag == "OK "
        print(f"[{flag}] fold {k}: test {int(pos[k])} shoplifting / {int(neg[k])} normal "
              f"(minority {share:.0%}), val sessions {[str(v) for v in val_g]} (minority {val_share:.0%})")
        test_set, val_set = set(test_g), set(val_g)
        folds.append({
            "fold": k,
            "test": df.loc[groups.isin(test_set), "rel_path"].tolist(),
            "val": df.loc[groups.isin(val_set), "rel_path"].tolist(),
            "train": df.loc[~groups.isin(test_set | val_set), "rel_path"].tolist(),
        })

    json.dump({"k": K, "group_col": a.group_col, "seed": a.seed, "folds": folds},
              open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")
    if not ok:
        print("Some folds are below the minimum class share. Sessions are too lumpy: "
              "try K=4, or split long single-class sessions by actor.")


if __name__ == "__main__":
    main()
