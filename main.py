import os, gc, copy, random, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader, WeightedRandomSampler, Dataset
from torchvision import datasets, transforms
import timm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_curve, auc,
)
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TRAIN_DIR  = r"D:\HYBRID\HYBRID DATASET\augmented_dataset\train"
VAL_DIR    = r"D:\HYBRID\HYBRID DATASET\split_dataset_folderclasses\val"
TEST_DIR   = r"D:\HYBRID\HYBRID DATASET\split_dataset_folderclasses\test"
OUTPUT_DIR = (r"D:\HYBRID\outputsreview")

IMG_SIZE    = 224
BATCH_SIZE  = 32
NUM_WORKERS = 2
USE_AMP     = True
EPOCHS         = 50
LR             = 1e-4
LR_BACKBONE    = 5e-6
WEIGHT_DECAY   = 1e-4
EARLY_STOP_PAT = 15
GRAD_CLIP      = 1.0
MIXUP_ALPHA    = 0.3
CUTMIX_ALPHA   = 1.0
USE_SWA        = True
SWA_START      = 0.75

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Device  : {DEVICE}",                         flush=True)
print(f"AMP     : {USE_AMP and DEVICE.type=='cuda'}", flush=True)
print(f"Workers : {NUM_WORKERS}",                    flush=True)
print(f"SWA     : {USE_SWA}",                        flush=True)

_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]

]

def make_weighted_sampler(dataset):
    targets = [s[1] for s in dataset.samples]
    counts  = np.bincount(targets)
    w       = 1.0 / counts[targets]
    return WeightedRandomSampler(w, len(w), replacement=True)


def _loader(ds, sampler=None, shuffle=False):
    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=(shuffle if sampler is None else False),
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=False,
        prefetch_factor=(2 if NUM_WORKERS > 0 else None),
    )

def get_loaders(train_dir, val_dir):
    train_ds = datasets.ImageFolder(train_dir, transform=TFM_TRAIN)
    val_ds   = datasets.ImageFolder(val_dir,   transform=TFM_VAL)
    sampler  = make_weighted_sampler(train_ds)
    return (_loader(train_ds, sampler=sampler),
            _loader(val_ds, shuffle=False),
            train_ds.classes, train_ds, val_ds)


class BinaryDRDataset(Dataset):
    def __init__(self, base_ds, no_dr_idx):
        self.base      = base_ds
        self.no_dr_idx = no_dr_idx
        self.samples   = [(p, 0 if l == no_dr_idx else 1)
                          for p, l in base_ds.samples]
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        img, lbl = self.base[i]
        return img, (0 if lbl == self.no_dr_idx else 1)


def get_binary_loaders(train_dir, val_dir):
    train_base = datasets.ImageFolder(train_dir, transform=TFM_TRAIN)
    val_base   = datasets.ImageFolder(val_dir,   transform=TFM_VAL)
    no_dr_idx  = next((v for k, v in train_base.class_to_idx.items()
                       if 'no' in k.lower()), 0)
    train_ds = BinaryDRDataset(train_base, no_dr_idx)
    val_ds   = BinaryDRDataset(val_base,   no_dr_idx)
    sampler  = make_weighted_sampler(train_ds)
    return (_loader(train_ds, sampler=sampler),
            _loader(val_ds, shuffle=False),
            ['No DR', 'DR'], train_ds, val_base, no_dr_idx)

def get_binary_test_loader(test_dir, no_dr_idx):
    base = datasets.ImageFolder(test_dir, transform=TFM_VAL)
    ds   = BinaryDRDataset(base, no_dr_idx)

    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    return loader

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )
    def forward(self, x):
        w = self.pool(x).squeeze(-1).squeeze(-1)
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        return x * w


class TemporalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim // 4, bias=False)
        self.v = nn.Linear(dim // 4, 1,   bias=False)
    def forward(self, x):
        w = torch.softmax(self.v(torch.tanh(self.q(x))).squeeze(-1), dim=1)
        return (x * w.unsqueeze(-1)).sum(1)


class EfficientNetGRU(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.backbone = timm.create_model(
            'efficientnet_b3', pretrained=True,
            num_classes=0, global_pool='',
        )
        feat_ch = self.backbone.num_features

        self.proj = nn.Sequential(
            nn.Conv2d(feat_ch, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(128, reduction=8)

        self.gru = nn.GRU(
            input_size=128, hidden_size=128,
            num_layers=2, batch_first=True,
            bidirectional=True, dropout=0.3,
        )
        self.attention = TemporalAttention(256)
        self.head = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.proj(feat)
        feat = self.se(feat)
        B, C, H, W = feat.shape
        seq  = feat.view(B, C, H * W).permute(0, 2, 1)
        out, _ = self.gru(seq)
        ctx  = self.attention(out)
        return self.head(ctx)

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, smoothing=0.05):
        super().__init__()
        self.gamma     = gamma
        self.weight    = weight
        self.smoothing = smoothing

    def forward(self, logits, targets):
        C        = logits.size(1)
        log_prob = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            smooth = torch.full_like(log_prob, self.smoothing / max(C - 1, 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        prob    = log_prob.exp()
        p_t     = (prob * smooth).sum(1, keepdim=True).clamp(0, 1)
        focal_w = (1 - p_t) ** self.gamma
        loss    = -(smooth * log_prob).sum(-1) * focal_w.squeeze()
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()

def compute_class_weights(dataset):
    tgts   = [s[1] for s in dataset.samples]
    counts = np.bincount(tgts)
    w      = len(tgts) / (len(counts) * counts.astype(float))
    return torch.tensor(w, dtype=torch.float32).to(DEVICE)


def mixup_data(x, y, alpha=0.3):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def mixup_loss(crit, pred, ya, yb, lam):
    return lam * crit(pred, ya) + (1 - lam) * crit(pred, yb)


def cutmix_data(x, y, alpha=1.0):
    lam   = np.random.beta(alpha, alpha)
    idx   = torch.randperm(x.size(0), device=x.device)
    _, _, H, W = x.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w   = int(W * cut_rat)
    cut_h   = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    x_new = x.clone()
    x_new[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam_adj = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    return x_new, y, y[idx], lam_adj


class EarlyStopping:
    def __init__(self, patience=15):
        self.patience  = patience
        self.counter   = 0
        self.best_loss = None
        self.best_wts  = None
        self.stop      = False

    def step(self, val_loss, model):
        if self.best_loss is None or val_loss < self.best_loss - 1e-4:
            self.best_loss = val_loss
            self.best_wts  = copy.deepcopy(model.state_dict())
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True


def train_one_epoch(model, loader, criterion, optimizer,
                    scheduler, scaler, use_mixup, swa_model=None,
                    swa_start_epoch=None, current_epoch=None, total_epochs=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    n = len(loader)

    for i, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(DEVICE, non_blocking=True), \
                       labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=USE_AMP and DEVICE.type == 'cuda'):
            aug_choice = random.random()
            if use_mixup and aug_choice < 0.33:
                imgs_aug, ya, yb, lam = mixup_data(imgs, labels, MIXUP_ALPHA)
                out  = model(imgs_aug)
                loss = mixup_loss(criterion, out, ya, yb, lam)
            elif use_mixup and aug_choice < 0.66:
                imgs_aug, ya, yb, lam = cutmix_data(imgs, labels, CUTMIX_ALPHA)
                out  = model(imgs_aug)
                loss = mixup_loss(criterion, out, ya, yb, lam)
            else:
                out  = model(imgs)
                loss = criterion(out, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        total      += imgs.size(0)

        if (i + 1) % max(1, n // 10) == 0 or (i + 1) == n:
            print(f"    Batch [{i+1}/{n}]  "
                  f"Loss={total_loss/total:.4f}  "
                  f"Acc={correct/total*100:.2f}%", flush=True)

    if (swa_model is not None and swa_start_epoch is not None
            and current_epoch is not None and current_epoch >= swa_start_epoch):
        swa_model.update_parameters(model)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    preds_l, labels_l, probs_l = [], [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE, non_blocking=True), \
                       labels.to(DEVICE, non_blocking=True)
        with autocast(enabled=USE_AMP and DEVICE.type == 'cuda'):
            out  = model(imgs)
            loss = criterion(out, labels)
        probs = torch.softmax(out.float(), dim=1)
        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
        preds_l.append(out.argmax(1).cpu())
        labels_l.append(labels.cpu())
        probs_l.append(probs.cpu())

    return (total_loss / total,
            correct / total,
            torch.cat(preds_l).numpy(),
            torch.cat(labels_l).numpy(),
            torch.cat(probs_l).numpy())


@torch.no_grad()
def evaluate_tta(model, data_dir, num_classes, is_binary=False, no_dr_idx=0):
    model.eval()
    all_tfms   = [TFM_VAL] + TFM_TTA
    acc_probs  = None
    all_labels = None

    for tfm in all_tfms:
        base = datasets.ImageFolder(data_dir, transform=tfm)
        ds   = BinaryDRDataset(base, no_dr_idx) if is_binary else base
        ldr  = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS,
                          pin_memory=(DEVICE.type == "cuda"),
                          persistent_workers=False)
        p_list, l_list = [], []
        for imgs, lbl in ldr:
            imgs = imgs.to(DEVICE, non_blocking=True)
            with autocast(enabled=USE_AMP and DEVICE.type == 'cuda'):
                p_list.append(torch.softmax(model(imgs).float(), dim=1).cpu())
            l_list.append(lbl)
        batch_probs = torch.cat(p_list, dim=0)
        acc_probs   = batch_probs if acc_probs is None else acc_probs + batch_probs
        if all_labels is None:
            all_labels = torch.cat(l_list, dim=0).numpy()

    acc_probs /= len(all_tfms)
    return acc_probs.argmax(1).numpy(), all_labels, acc_probs.numpy()

def print_metrics(split, preds, labels, class_names):
    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average='macro', zero_division=0)
    rec  = recall_score(labels, preds,    average='macro', zero_division=0)
    f1   = f1_score(labels, preds,        average='macro', zero_division=0)
    print(f"\n{'='*60}", flush=True)
    print(f"  {split.upper()} METRICS", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  Accuracy  : {acc*100:.2f}%", flush=True)
    print(f"  Precision : {prec:.4f}  (macro)", flush=True)
    print(f"  Recall    : {rec:.4f}  (macro)", flush=True)
    print(f"  F1-Score  : {f1:.4f}  (macro)", flush=True)
    print(classification_report(labels, preds,
                                target_names=class_names,
                                zero_division=0), flush=True)
    return acc, prec, rec, f1

def plot_cm(cm_arr, class_names, title, path):
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n * 1.6), max(5, n * 1.4)))
    im = ax.imshow(cm_arr, cmap='Blues')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for i in range(n):
        for j in range(n):
            # Choose white or black text based on cell value
            c = 'white' if cm_arr[i, j] > cm_arr.max() / 2 else 'black'
            ax.text(j, i, str(cm_arr[i, j]),
                    ha='center', va='center', fontsize=11,
                    color=c, fontweight='bold')
    ax.set_xticks(range(n));  ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=35, ha='right', fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True',      fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}", flush=True)


def plot_auc(labels, probs, class_names, title, path):
    n_cls    = len(class_names)
    lbl_bin  = label_binarize(labels, classes=list(range(n_cls)))
    colors   = plt.cm.tab10(np.linspace(0, 1, n_cls))
    xi       = np.linspace(0, 1, 300)
    mean_tpr = np.zeros(300)
    fig, ax  = plt.subplots(figsize=(8, 6))
    for i, (cls, col) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(lbl_bin[:, i], probs[:, i])
        ra          = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, lw=1.8, label=f'{cls}  AUC={ra:.3f}')
        mean_tpr   += np.interp(xi, fpr, tpr)
    mean_tpr /= n_cls
    ax.plot(xi, mean_tpr, 'k--', lw=2.5,
            label=f'Macro AUC={auc(xi, mean_tpr):.3f}')
    ax.plot([0, 1], [0, 1], 'grey', lw=1, ls=':')
    ax.set_xlim([-0.01, 1.01]); ax.set_ylim([-0.01, 1.02])
    ax.set_xlabel('FPR', fontsize=12); ax.set_ylabel('TPR', fontsize=12)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}", flush=True)
    return auc(xi, mean_tpr)


def plot_curves(history, tag):
    ep = range(1, len(history['train_loss']) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(ep, history['train_loss'], 'b-', label='Train')
    ax[0].plot(ep, history['val_loss'],   'r-', label='Val')
    ax[0].set_title(f'{tag} – Loss', fontweight='bold')
    ax[0].set_xlabel('Epoch'); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, [a * 100 for a in history['train_acc']], 'b-', label='Train')
    ax[1].plot(ep, [a * 100 for a in history['val_acc']],   'r-', label='Val')
    ax[1].set_title(f'{tag} – Accuracy (%)', fontweight='bold')
    ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Acc %')
    ax[1].legend(); ax[1].grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, f"{tag}_curves.png")
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {p}", flush=True)


def train_model(model, train_loader, val_loader, class_names,
                tag, num_classes, train_ds, val_dir,
                val_ds_raw, use_mixup=True,
                is_binary=False, no_dr_idx=0,
                label_smoothing=0.08):

    cw = compute_class_weights(train_ds)
    print(f"  Class weights : {cw.cpu().numpy().round(3)}", flush=True)

    criterion      = FocalLoss(gamma=2.0, weight=cw,   smoothing=label_smoothing)
    criterion_eval = FocalLoss(gamma=0.0, weight=None, smoothing=0.0)

    bb_params   = list(model.backbone.parameters())
    head_params = [p for p in model.parameters()
                   if not any(p is q for q in bb_params)]
    optimizer = optim.AdamW([
        {'params': bb_params,   'lr': LR_BACKBONE},
        {'params': head_params, 'lr': LR},
    ], weight_decay=WEIGHT_DECAY)

    steps_per_epoch = len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[LR_BACKBONE * 10, LR * 10],
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        pct_start=0.1,
        anneal_strategy='cos',
    )

    scaler  = GradScaler(enabled=(USE_AMP and DEVICE.type == 'cuda'))
    stopper = EarlyStopping(patience=EARLY_STOP_PAT)
    history = {'train_loss': [], 'val_loss': [],
               'train_acc':  [], 'val_acc':  []}

    swa_model     = None
    swa_scheduler = None
    swa_start_ep  = None
    if USE_SWA and DEVICE.type == 'cuda':
        swa_model    = torch.optim.swa_utils.AveragedModel(model)
        swa_scheduler = torch.optim.swa_utils.SWALR(
            optimizer, swa_lr=1e-5, anneal_epochs=5)
        swa_start_ep  = max(1, int(EPOCHS * SWA_START))
        print(f"  SWA starts at epoch {swa_start_ep}", flush=True)

    print(f"\n{'#'*65}", flush=True)
    print(f"  [{tag}]  device={DEVICE}  AMP={scaler.is_enabled()}", flush=True)
    print(f"  IMG={IMG_SIZE}  BATCH={BATCH_SIZE}  EPOCHS={EPOCHS}", flush=True)
    print(f"{'#'*65}", flush=True)

    best_val = 0.0

    for epoch in range(1, EPOCHS + 1):
        print(f"\n── Epoch [{epoch}/{EPOCHS}] ──────────────────────────────",
              flush=True)

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion,
            optimizer, scheduler, scaler, use_mixup,
            swa_model=swa_model,
            swa_start_epoch=swa_start_ep,
            current_epoch=epoch,
            total_epochs=EPOCHS,
        )

        eval_model = model
        if swa_model is not None and swa_start_ep is not None and epoch >= swa_start_ep:
            torch.optim.swa_utils.update_bn(train_loader, swa_model, device=DEVICE)
            eval_model = swa_model
            if swa_scheduler is not None:
                swa_scheduler.step()

        vl_loss, vl_acc, _, _, _ = evaluate(eval_model, val_loader, criterion_eval)
        stopper.step(vl_loss, eval_model)

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(vl_acc)

        if vl_acc > best_val:
            best_val = vl_acc

        lr_now = optimizer.param_groups[1]['lr']
        print(f"  ► Train Loss={tr_loss:.4f}  Acc={tr_acc*100:.2f}%  |  "
              f"Val Loss={vl_loss:.4f}  Acc={vl_acc*100:.2f}%  "
              f"[Best={best_val*100:.2f}%]  LR={lr_now:.2e}",
              flush=True)

        if stopper.stop:
            print(f"  Early stopping at epoch {epoch}.", flush=True)
            break

    if stopper.best_wts is not None:
        eval_model.load_state_dict(stopper.best_wts)

    pth = os.path.join(OUTPUT_DIR, f"{tag}_model.pth")
    torch.save(eval_model.state_dict(), pth)
    print(f"\n  Model saved → {pth}", flush=True)

    plot_curves(history, tag)

    print("\n  Running TTA evaluation on VALIDATION …", flush=True)
    vl_preds, vl_labels, vl_probs = evaluate_tta(
        eval_model, val_dir, num_classes,
        is_binary=is_binary, no_dr_idx=no_dr_idx)

    _, _, tr_preds, tr_labels, _ = evaluate(eval_model, train_loader, criterion_eval)

    print("\n── TRAIN ──", flush=True)
    print_metrics("Train", tr_preds, tr_labels, class_names)
    print("\n── VALIDATION (TTA) ──", flush=True)
    print_metrics("Validation", vl_preds, vl_labels, class_names)

    # Confusion matrices for train and val
    for preds, lbls, split in [(vl_preds, vl_labels, 'val'),
                                (tr_preds, tr_labels, 'train')]:
        plot_cm(confusion_matrix(lbls, preds), class_names,
                f"Confusion Matrix – {tag} ({split})",
                os.path.join(OUTPUT_DIR, f"{tag}_{split}_cm.png"))

    macro_auc = plot_auc(
        vl_labels, vl_probs, class_names,
        f"ROC-AUC – {tag} (Validation)",
        os.path.join(OUTPUT_DIR, f"{tag}_auc.png"))
    print(f"  Macro AUC = {macro_auc:.4f}", flush=True)

    print(f"\n{'='*65}", flush=True)
print(f"  TESTING on TEST SET:  {TEST_DIR}", flush=True)
print(f"{'='*65}", flush=True)


if not is_binary:
    test_preds, test_labels, test_probs = evaluate_tta(
        eval_model, TEST_DIR, num_classes)

else:
    test_loader = get_binary_test_loader(TEST_DIR, no_dr_idx)

    test_loss, test_acc, test_preds, test_labels, test_probs = evaluate(
        eval_model, test_loader, criterion_eval)

    print_metrics("Test", test_preds, test_labels, class_names)

    plot_cm(confusion_matrix(test_labels, test_preds), class_names,
            f"Confusion Matrix – {tag} (TEST)",
            os.path.join(OUTPUT_DIR, f"{tag}_test_cm.png"))

    test_auc = plot_auc(
        test_labels, test_probs, class_names,
        f"ROC-AUC – {tag} (Test)",
        os.path.join(OUTPUT_DIR, f"{tag}_test_auc.png"))
    print(f"  Test Macro AUC = {test_auc:.4f}", flush=True)

    return eval_model

def main():
    import time
    t0 = time.time()

    print("\n" + "=" * 65, flush=True)
    print("  MULTI-CLASS  (5 DR Stages)", flush=True)
    print("=" * 65, flush=True)

    tl_m, vl_m, cls_m, tds_m, vds_m = get_loaders(TRAIN_DIR, VAL_DIR)
    print(f"  Classes      : {cls_m}", flush=True)
    print(f"  Train batches: {len(tl_m)}  |  Val batches: {len(vl_m)}", flush=True)
    print(f"  Samples/epoch: {len(tl_m)*BATCH_SIZE}", flush=True)

    model_m = EfficientNetGRU(num_classes=len(cls_m), dropout=0.35).to(DEVICE)
    print(f"  Parameters   : "
          f"{sum(p.numel() for p in model_m.parameters() if p.requires_grad):,}",
          flush=True)

    train_model(model_m, tl_m, vl_m, cls_m,
                "MultiClass", len(cls_m), tds_m,
                VAL_DIR, vds_m, use_mixup=True,
                label_smoothing=0.08)

    # ── Release multi-class resources before binary (prevents error 1455) ───
    print("\n  [Releasing multi-class resources …]", flush=True)
    del model_m, tl_m, vl_m, tds_m, vds_m
    gc.collect()
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    print("  [Done. Starting binary training.]", flush=True)

    print("\n" + "=" * 65, flush=True)
    print("  BINARY  (No DR vs DR)", flush=True)
    print("=" * 65, flush=True)

    tl_b, vl_b, cls_b, tds_b, vds_b, no_dr_idx = \
        get_binary_loaders(TRAIN_DIR, VAL_DIR)

    model_b = EfficientNetGRU(num_classes=2, dropout=0.4).to(DEVICE)
    print(f"  Parameters : "
          f"{sum(p.numel() for p in model_b.parameters() if p.requires_grad):,}",
          flush=True)

    train_model(model_b, tl_b, vl_b, cls_b,
                "Binary", 2, tds_b,
                VAL_DIR, vds_b, use_mixup=False,
                is_binary=True, no_dr_idx=no_dr_idx,
                label_smoothing=0.05)

    elapsed = (time.time() - t0) / 60
    print(f"\n\n✅  Done in {elapsed:.1f} minutes!", flush=True)
    print(f"   Outputs → {OUTPUT_DIR}/", flush=True)
    print("   *_model.pth   | *_train_cm.png | *_val_cm.png | *_test_cm.png", flush=True)
    print("   *_auc.png     | *_test_auc.png | *_curves.png", flush=True)
    print("\n   → Now run:  python xai_dr.py  for Grad-CAM visualizations", flush=True)

if __name__ == "__main__":
    main()
