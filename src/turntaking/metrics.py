import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

# Clip classification metrics and development-only threshold selection.
def validate(labels, probabilities):
    y, p = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or set(y.tolist()) != {0, 1}:
        raise ValueError("Aligned 1-D labels containing both 0 and 1 are required")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    return y, p

def evaluate(labels, probabilities, threshold=0.5):
    y, p = validate(labels, probabilities)
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(accuracy=float(accuracy_score(y,pred)), macro_f1=float(f1_score(y,pred,average="macro")),
                auroc=float(roc_auc_score(y,p)), false_positive_rate=float(fp/(fp+tn)),
                endpoint_recall=float(tp/(tp+fn)), missed_endpoint_rate=float(fn/(fn+tp)),
                confusion_matrix=[[int(tn),int(fp)],[int(fn),int(tp)]])

def select_threshold(labels, probabilities, max_fpr=0.05):
    y,p = validate(labels, probabilities)
    if not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be in [0,1]")
    fpr,tpr,thresholds = roc_curve(y,p,drop_intermediate=False)
    eligible = np.flatnonzero(fpr <= max_fpr)
    idx = eligible[np.argmax(tpr[eligible])]
    # A threshold just above 1 safely represents an abstain-all operating point.
    threshold = float(thresholds[idx])
    if not np.isfinite(threshold): threshold = float(np.nextafter(1., 2.))
    return dict(threshold=threshold, dev_fpr=float(fpr[idx]), dev_recall=float(tpr[idx]))
