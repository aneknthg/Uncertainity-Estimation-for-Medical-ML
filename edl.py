# edl.py — DenseNet121 + Evidential Deep Learning (Dirichlet).  Same split/metrics as mc_dropout.py.
# %% Setup
from common import *
import torch.nn as nn, torch.nn.functional as F, torch.optim as optim
import torchvision.models as models
from scipy.special import digamma

seed_everything(); device = get_device(); print("Device:", device)
base = find_base()
splits = make_splits(base)                       # identical split to mc_dropout.py
train_loader, val_loader, test_loader = make_loaders(splits)

counts = np.bincount(splits["y_train"], minlength=2)
class_weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
print("class_weights:", class_weights.cpu().numpy())

# %% Model + loss
class EvidentialDenseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = models.densenet121(weights="IMAGENET1K_V1").features
        self.fc = nn.Linear(1024, 2)
    def forward(self, x):
        x = torch.relu(self.features(x))
        x = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
        return F.softplus(self.fc(x)) + 1                 # Dirichlet alpha = evidence + 1

def kl_to_uniform(alpha):
    beta = torch.ones_like(alpha)
    S_a, S_b = alpha.sum(1, keepdim=True), beta.sum(1, keepdim=True)
    lnB = torch.lgamma(S_a) - torch.lgamma(alpha).sum(1, keepdim=True)
    lnB_uni = torch.lgamma(beta).sum(1, keepdim=True) - torch.lgamma(S_b)
    dg0, dg1 = torch.digamma(S_a), torch.digamma(alpha)
    return ((alpha - beta) * (dg1 - dg0)).sum(1, keepdim=True) + lnB + lnB_uni

def edl_loss(alpha, target, epoch, anneal_step=10):
    y = F.one_hot(target, 2).float()
    S = alpha.sum(1, keepdim=True)
    m = alpha / S
    A = ((y - m) ** 2).sum(1, keepdim=True)
    B = (alpha * (S - alpha) / (S * S * (S + 1))).sum(1, keepdim=True)
    alpha_hat = y + (1 - y) * alpha                       # remove evidence for the true class
    loss = A + B + min(1.0, epoch / anneal_step) * kl_to_uniform(alpha_hat)
    return (loss.squeeze(1) * class_weights[target]).mean()

model = EvidentialDenseNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=5e-5)
FREEZE_EPOCHS, EPOCHS, ANNEAL = 2, 15, 10

# %% Train (best epoch by VAL loss with full KL weight, so epochs are comparable)
def epoch_run(loader, train, epoch):
    model.train(train)
    if train and epoch < FREEZE_EPOCHS:
        model.features.eval()                              # frozen backbone: keep BN stats fixed
    total, n = 0.0, 0
    for imgs, y in loader:
        imgs, y = imgs.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            loss = edl_loss(model(imgs), y, epoch if train else ANNEAL, ANNEAL)
        if train:
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += loss.item() * len(y); n += len(y)
    return total / n

for p in model.features.parameters():
    p.requires_grad = False
best, bad, patience = float("inf"), 0, 5
for ep in range(EPOCHS):
    if ep == FREEZE_EPOCHS:
        for p in model.features.parameters():
            p.requires_grad = True
    tr, vl = epoch_run(train_loader, True, ep), epoch_run(val_loader, False, ep)
    print(f"Ep {ep+1:02d} | train loss {tr:.4f} | val loss {vl:.4f}")
    if ep >= FREEZE_EPOCHS:                                # only select among fine-tuned epochs
        if vl < best:
            best, bad = vl, 0; torch.save(model.state_dict(), "edl_best.pth")
        else:
            bad += 1
            if bad >= patience:
                print("Early stop"); break
model.load_state_dict(torch.load("edl_best.pth", map_location=device))

# %% Inference + uncertainty decomposition
@torch.no_grad()
def predict(loader):
    model.eval()
    A, Y = [], []
    for imgs, y in loader:
        A.append(model(imgs.to(device)).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(A), np.concatenate(Y)

def summarize(alpha):
    eps = 1e-8
    S = alpha.sum(1)
    p = alpha / S[:, None]
    total = -(p * np.log(p + eps)).sum(1)                                     # predictive entropy
    aleatoric = (p * (digamma(S + 1)[:, None] - digamma(alpha + 1))).sum(1)   # E[H(p)] under Dirichlet
    return p[:, 1], {"vacuity": 2.0 / S, "entropy": total,
                     "aleatoric": aleatoric, "epistemic_MI": total - aleatoric}

a_val, y_val = predict(val_loader);   p_val, _ = summarize(a_val)
a_test, y_test = predict(test_loader); p_test, unc_test = summarize(a_test)

# %% Evaluate: threshold from VAL, applied once to TEST
evaluate_and_save("edl", y_val, p_val, y_test, p_test, unc_test)
