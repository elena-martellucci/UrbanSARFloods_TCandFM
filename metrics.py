"""Confusion matrix and class scores for the three UrbanSARFloods classes."""

import numpy as np

CLASS_NAMES = ("NF", "FO", "FU")


def confusion_matrix(labels, predictions, ignore_label=255):
    valid = labels != ignore_label
    return np.bincount(3 * labels[valid] + predictions[valid], minlength=9).reshape(3, 3)


def scores(confusion):
    confusion = np.asarray(confusion, dtype=np.float64)
    hits = np.diag(confusion)
    labelled = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = hits / predicted
        recall = hits / labelled
        f1 = 2 * hits / (labelled + predicted)
    result = {"macro_f1": float(np.nanmean(f1)) if np.isfinite(f1).any() else float("nan")}
    for index, name in enumerate(CLASS_NAMES):
        result[f"{name}_f1"] = float(f1[index])
        result[f"{name}_precision"] = float(precision[index])
        result[f"{name}_recall"] = float(recall[index])
    return result
