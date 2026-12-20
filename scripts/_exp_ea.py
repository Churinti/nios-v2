from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_motor_imagery_v2_onnx as _tm

_load_subjects = _tm._load_subjects
LABELS = _tm.LABELS
import train_motor_imagery_v2_onnx as _tm

CHANNELS = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"]


def inv_sqrtm(m):
    w, v = np.linalg.eigh((m + m.T) / 2)
    w = np.clip(w, 1e-12, None)
    return (v * (1.0 / np.sqrt(w))) @ v.T


def cov_epoch(epoch):
    c = np.atleast_2d(np.cov(epoch))
    c = (c + c.T) / 2 + np.eye(c.shape[0]) * 1e-6
    return c


def features_aligned(epoch, whitener):
    cov = cov_epoch(epoch)
    wcov = whitener @ cov @ whitener.T
    wcov = (wcov + wcov.T) / 2
    # logm
    w, v = np.linalg.eigh(wcov)
    w = np.clip(w, 1e-12, None)
    logm = (v * np.log(w)) @ v.T
    logm = (logm + logm.T) / 2
    # upper vector
    idx = np.triu_indices(logm.shape[0])
    return logm[idx]


def main():
    batches, labels_batches, _groups, meta = _load_subjects([1,2,3,4,5,6,7,8,9], CHANNELS)
    meta["sampling_rate"]
    n = len(batches)
    # per-subject whitener
    whiteners = []
    for i in range(n):
        covs = np.array([cov_epoch(e) for e in batches[i]])
        ref = covs.mean(axis=0)
        ref = (ref + ref.T) / 2
        whiteners.append(inv_sqrtm(ref))

    # LOSO
    accs = []
    for test_idx in range(n):
        # train features
        Xtr_list = []
        ytr_list = []
        for i in range(n):
            if i == test_idx:
                continue
            for e, lab in zip(batches[i], labels_batches[i], strict=False):
                Xtr_list.append(features_aligned(e, whiteners[i]))
                ytr_list.append(int(lab))
        Xtr = np.array(Xtr_list)
        ytr = np.array(ytr_list)
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        lda = LinearDiscriminantAnalysis()
        lda.fit(Xtr, ytr)
        # predict test
        Xte = np.array([features_aligned(e, whiteners[test_idx]) for e in batches[test_idx]])
        preds = lda.predict(Xte)
        acc = float(np.mean(np.array(preds) == labels_batches[test_idx]))
        accs.append(acc)
        print(f"  subj {test_idx+1}: {acc:.4f}")
    print(f"Mean: {np.mean(accs):.4f}")


if __name__ == "__main__":
    main()