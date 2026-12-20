from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_motor_imagery_v2_onnx as _tm

_load_subjects = _tm._load_subjects

CHANNELS = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"]


def cov_epoch(epoch):
    c = np.atleast_2d(np.cov(epoch))
    c = (c + c.T) / 2 + np.eye(c.shape[0]) * 1e-6
    return c


def rie_dist(A, B):
    # affine-invariant Riemannian distance
    M = np.linalg.solve(A, B)
    w = np.linalg.eigvalsh(M)
    w = np.clip(w, 1e-12, None)
    return float(np.sqrt(np.sum(np.log(w) ** 2)))


def riemann_mean(covs, max_iter=10):
    # geometric mean via fixed point
    M = covs[0].copy()
    for _ in range(max_iter):
        # M_new = M^{1/2} (M^{-1/2} (prod) M^{-1/2})^{1/2} M^{1/2} ... simplify: arithmetic of logm
        # Use tangent mean approximation for speed
        logs = []
        for c in covs:
            w, v = np.linalg.eigh(c)
            w = np.clip(w, 1e-12, None)
            # logm(c) in common basis not possible; use Euclidean mean of matrix log via eig of each then average matrices (approx)
            logs.append((v * np.log(w)) @ v.T)
        M = np.mean(logs, axis=0)
        # expm
        w, v = np.linalg.eigh(M)
        M = (v * np.exp(w)) @ v.T
        M = (M + M.T) / 2
    return M


def main():
    batches, labels_batches, _groups, _meta = _load_subjects([1,2,3,4,5,6,7,8,9], CHANNELS)
    n = len(batches)
    # per-subject EA whitener (arithmetic mean ref)
    whiteners = []
    for i in range(n):
        covs = np.array([cov_epoch(e) for e in batches[i]])
        ref = covs.mean(axis=0)
        ref = (ref + ref.T) / 2
        w, v = np.linalg.eigh(ref)
        w = np.clip(w, 1e-12, None)
        whiteners.append((v * (1.0/np.sqrt(w))) @ v.T)

    def align(epoch, W):
        cov = cov_epoch(epoch)
        wcov = W @ cov @ W.T
        return (wcov + wcov.T) / 2

    accs = []
    for test_idx in range(n):
        # train: collect aligned covs per class
        class_covs = {0: [], 1: []}
        for i in range(n):
            if i == test_idx:
                continue
            for e, lab in zip(batches[i], labels_batches[i], strict=False):
                class_covs[int(lab)].append(align(e, whiteners[i]))
        # Riemannian mean per class
        centroids = {cls: riemann_mean(np.array(cs)) for cls, cs in class_covs.items()}
        # predict
        preds = []
        for e in batches[test_idx]:
            c = align(e, whiteners[test_idx])
            d0 = rie_dist(c, centroids[0])
            d1 = rie_dist(c, centroids[1])
            preds.append(0 if d0 < d1 else 1)
        acc = float(np.mean(np.array(preds) == labels_batches[test_idx]))
        accs.append(acc)
        print(f"  subj {test_idx+1}: {acc:.4f}")
    print(f"Mean: {np.mean(accs):.4f}")


if __name__ == "__main__":
    main()