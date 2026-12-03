# mc_dropout.py — DenseNet121 + MC Dropout.  Run cell by cell (# %%) or as a script.
# %% Setup
from common import *
import torch.nn as nn, torch.nn.functional as F, torch.optim as optim
import torchvision.models as models

seed_everything(); device = get_device(); print("Device:", device)
base = find_base()
splits = make_splits(base)
train_loader, val_loader, test_loader = make_loaders(splits)

# FIX: pos_weight must be n_neg / n_pos (<1 here) to up-weight the MINORITY class.
# The old code used n_pos / n_neg (2.89), which up-weighted the majority class.
n_neg, n_pos = int((splits["y_train"] == 0).sum()), int((splits["y_train"] == 1).sum())
pos_weight = torch.tensor([n_neg / n_pos], device=device)
print(f"pos_weight = {pos_weight.item():.3f}")

# %% Model: dropout in the head only (backbone deterministic -> features computed once for MC)
class MCDropoutDenseNet(nn.Module):
    def __init__(self, p=0.2):
        super().__init__()
        self.features = models.densenet121(weights="IMAGENET1K_V1").features
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(1024, 256), nn.ReLU(),
                                  nn.Dropout(p), nn.Linear(256, 1))
    def encode(self, x):
        x = torch.relu(self.features(x))
        return torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
    def forward(self, x):
        return self.head(self.encode(x)).squeeze(1)

model = MCDropoutDenseNet(0.2).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

# %% Train (early stopping on VAL loss)
def run_epoch(loader, train):
    model.train(train)
    total, n = 0.0, 0
    for imgs, y in loader:
        imgs, y = imgs.to(device), y.float().to(device)
        with torch.set_grad_enabled(train):
            loss = criterion(model(imgs), y)
        if train:
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += loss.item() * len(y); n += len(y)
    return total / n

best, bad, patience = float("inf"), 0, 4
for ep in range(15):
    tr, vl = run_epoch(train_loader, True), run_epoch(val_loader, False)
    scheduler.step(vl)
    print(f"Ep {ep+1:02d} | train loss {tr:.4f} | val loss {vl:.4f}")
    if vl < best:
        best, bad = vl, 0; torch.save(model.state_dict(), "mc_dropout_best.pth")
    else:
        bad += 1
        if bad >= patience:
            print("Early stop"); break
model.load_state_dict(torch.load("mc_dropout_best.pth", map_location=device))

# %% MC Dropout inference
@torch.no_grad()
def mc_predict(loader, T=100):
    model.eval()                                          # BatchNorm frozen
    for m in model.head.modules():
        if isinstance(m, nn.Dropout):
            m.train()                                     # only dropout stays stochastic
    P, Y = [], []
    for imgs, y in loader:
        z = model.encode(imgs.to(device))                 # deterministic, computed once
        P.append(torch.stack([torch.sigmoid(model.head(z).squeeze(1)) for _ in range(T)]).cpu().numpy())
        Y.append(y.numpy())
    model.eval()
    return np.concatenate(P, 1), np.concatenate(Y)        # (T, N), (N,)

def summarize(P):
    eps = 1e-8
    H = lambda p: -(p * np.log(p + eps) + (1 - p) * np.log(1 - p + eps))
    mean = P.mean(0)
    total, aleatoric = H(mean), H(P).mean(0)
    return mean, {"entropy": total, "epistemic_MI": total - aleatoric, "variance": P.var(0)}

P_val, y_val = mc_predict(val_loader);   p_val, _ = summarize(P_val)
P_test, y_test = mc_predict(test_loader); p_test, unc_test = summarize(P_test)

# %% Evaluate: threshold from VAL, applied once to TEST
evaluate_and_save("mc_dropout", y_val, p_val, y_test, p_test, unc_test)
