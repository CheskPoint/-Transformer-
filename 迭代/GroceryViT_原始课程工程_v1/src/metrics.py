"""Keep all confusion columns even when a validation class is absent."""
import numpy as np


def classification_metrics(truth, prediction, classes):
    y, p = np.asarray(truth), np.asarray(prediction)
    if y.ndim != 1 or not y.size or y.shape != p.shape:
        raise ValueError("Expected nonempty paired label vectors")
    if min(y.min(), p.min()) < 0 or max(y.max(), p.max()) >= classes:
        raise ValueError("Invalid class index")
    matrix = np.bincount(classes * y + p, minlength=classes**2).reshape(classes, classes)
    support, predicted, tp = matrix.sum(1), matrix.sum(0), matrix.diagonal()
    active = support > 0
    result = dict(accuracy=float(tp.sum() / y.size), support=support.tolist(),
                  labels=np.flatnonzero(active).tolist(), missing=np.flatnonzero(~active).tolist())
    for key, numerator, denominator in (("precision", tp, predicted), ("recall", tp, support),
                                        ("f1", 2 * tp, support + predicted)):
        result["macro_" + key] = float((numerator / denominator.clip(min=1))[active].mean())
    return result, matrix
