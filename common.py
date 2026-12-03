# common.py — shared by mc_dropout.py, edl.py, compare.py
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # unsupported MPS ops fall back to CPU
import re, random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_curve, roc_auc_score, f1_score,
                             recall_score, brier_score_loss)

SEED = 42
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ---------------------------------------------------------------- setup
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_base():
    """Download (cached) and locate the folder that holds train/ and test/."""
    import kagglehub
    root = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
    for dp, dn, _ in os.walk(root):
        if "train" in dn and "test" in dn:
            return dp
    raise FileNotFoundError("train/ and test/ not found under " + root)


# ---------------------------------------------------------------- data
def list_images(folder):
    paths, labels = [], []
    for label, cls in enumerate(["NORMAL", "PNEUMONIA"]):      # NORMAL=0, PNEUMONIA=1
        d = os.path.join(folder, cls)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpeg", ".jpg", ".png")):
                paths.append(os.path.join(d, f)); labels.append(label)
    return np.array(paths), np.array(labels)


def patient_id(path):
    """person12_bacteria_45.jpeg -> P12 ; IM-0115-0001.jpeg / NORMAL2-IM-0373-0001.jpeg -> N0115 / N0373"""
    name = os.path.basename(path)
    m = re.match(r"person(\d+)_", name, re.I)
    if m:
        return "P" + m.group(1)
    m = re.search(r"IM-(\d{4})", name)
    if m:
        return "N" + m.group(1)
    return "U" + name          # unknown pattern: treat file as its own patient


def make_splits(base, n_splits=6, seed=SEED):
    """Patient-level train/val split carved from official train (official val has only 16 images).
    Test = official test, untouched."""
    paths, labels = list_images(os.path.join(base, "train"))
    groups = np.array([patient_id(p) for p in paths])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(paths, labels, groups))
    assert not (set(groups[tr]) & set(groups[va])), "patient leakage between train and val!"
    te_paths, te_labels = list_images(os.path.join(base, "test"))
    s = dict(x_train=paths[tr], y_train=labels[tr], x_val=paths[va], y_val=labels[va],
             x_test=te_paths, y_test=te_labels)
    for k in ["train", "val", "test"]:
        y = s["y_" + k]
        print(f"{k:5s}: n={len(y):5d}  normal={int((y==0).sum()):5d}  pneumonia={int((y==1).sum()):5d}")
    print(f"patients  train={len(set(groups[tr]))}  val={len(set(groups[va]))}  (no overlap)")
    return s


class XrayDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), int(self.labels[i])


train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([                      # NO augmentation for val/test
    transforms.Resize((224, 224)),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def make_loaders(s, batch_size=32):
    g = torch.Generator(); g.manual_seed(SEED)
    kw = dict(batch_size=batch_size, num_workers=0)   # num_workers=0: avoids macOS spawn errors
    return (DataLoader(XrayDataset(s["x_train"], s["y_train"], train_tf), shuffle=True, generator=g, **kw),
            DataLoader(XrayDataset(s["x_val"],   s["y_val"],   eval_tf),  shuffle=False, **kw),
            DataLoader(XrayDataset(s["x_test"],  s["y_test"],  eval_tf),  shuffle=False, **kw))


# ---------------------------------------------------------------- metrics
def youden_threshold(y, p):
    """Threshold maximising sensitivity+specificity-1. Call on VALIDATION data only."""
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    j[~np.isfinite(thr)] = -1
    return float(thr[np.argmax(j)])


def ece_top_label(p, y, thr=0.5, n_bins=10):
    pred = (p > thr).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(err)


def metrics(y, p, thr):
    pred = (p > thr).astype(int)
    return dict(acc=float((pred == y).mean()),
                auc=float(roc_auc_score(y, p)),
                recall_pneu=float(recall_score(y, pred, pos_label=1)),
                recall_normal=float(recall_score(y, pred, pos_label=0)),
                f1_pneu=float(f1_score(y, pred, pos_label=1)),
                ece=ece_top_label(p, y, 0.5),
                brier=float(brier_score_loss(y, p)))


def print_metrics(tag, m):
    print(f"{tag:34s} acc={m['acc']:.3f} auc={m['auc']:.3f} "
          f"recall(pneu)={m['recall_pneu']:.3f} recall(normal)={m['recall_normal']:.3f} "
          f"F1(pneu)={m['f1_pneu']:.3f} ECE={m['ece']:.3f} Brier={m['brier']:.3f}")


def error_detection_auc(y, p, thr, unc):
    """Does uncertainty rank wrong predictions above correct ones? 0.5 = useless, 1.0 = perfect."""
    err = ((p > thr).astype(int) != y).astype(int)
    return float(roc_auc_score(err, unc)) if 0 < err.sum() < len(err) else float("nan")


def deferral_table(y, p, thr, unc, rates=(0, .05, .10, .20, .30)):
    order = np.argsort(unc)                       # most confident first
    print(f"  {'defer':>6} {'kept':>5} {'acc':>6} {'recall(pneu)':>13} {'recall(normal)':>15}")
    for r in rates:
        keep = order[: int(len(y) * (1 - r))]
        pred = (p[keep] > thr).astype(int); yy = y[keep]
        rp = (pred[yy == 1] == 1).mean() if (yy == 1).any() else float("nan")
        rn = (pred[yy == 0] == 0).mean() if (yy == 0).any() else float("nan")
        print(f"  {r*100:5.0f}% {len(keep):5d} {(pred == yy).mean():6.3f} {rp:13.3f} {rn:15.3f}")


def evaluate_and_save(name, y_val, p_val, y_test, p_test, unc_test):
    """Threshold is chosen on VAL, then applied once to TEST."""
    thr = youden_threshold(y_val, p_val)
    print(f"\n===== {name} =====")
    print(f"Threshold chosen on validation (Youden's J): {thr:.3f}")
    print_metrics("VAL  @ chosen thr", metrics(y_val, p_val, thr))
    print_metrics("TEST @ 0.5", metrics(y_test, p_test, 0.5))
    print_metrics(f"TEST @ val-chosen thr ({thr:.3f})", metrics(y_test, p_test, thr))
    print("\nError detection AUROC on TEST (higher = uncertainty flags mistakes):")
    for k, u in unc_test.items():
        print(f"  {k:14s} {error_detection_auc(y_test, p_test, thr, u):.3f}")
    first = next(iter(unc_test))
    print(f"\nDeferral by '{first}' (TEST):")
    deferral_table(y_test, p_test, thr, unc_test[first])
    np.savez(f"results_{name}.npz", y_val=y_val, p_val=p_val, y_test=y_test, p_test=p_test,
             **{"unc_" + k: v for k, v in unc_test.items()})
    return thr
