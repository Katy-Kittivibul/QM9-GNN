import os
import sys
import time
import math
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.qe_gnn import QEGNN
from training.uncertainty_loss import UncertaintyLoss
from data.dataset_loader import load_qm9_cached


def warmup_cosine_lr(epoch, warmup_epochs, lr_start, lr_peak, lr_end, total_epochs):
    if epoch <= warmup_epochs:
        return lr_start + (lr_peak - lr_start) * (epoch - 1) / max(warmup_epochs - 1, 1)
    progress = (epoch - warmup_epochs - 1) / max(total_epochs - warmup_epochs - 1, 1)
    return lr_end + 0.5 * (lr_peak - lr_end) * (1 + math.cos(math.pi * progress))


def train_epoch(model, loader, criterion, optimiser, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimiser.zero_grad()
        preds, _ = model(batch)
        loss, _ = criterion(preds, batch.y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        preds, _ = model(batch)
        loss, _ = criterion(preds, batch.y)
        total_loss += loss.item()
    return total_loss / len(loader)


def train(config):
    if torch.cuda.is_available():
        # Force RTX 3050, not Intel integrated GPU
        torch.cuda.set_device(0)
        device = torch.device('cuda:0')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    os.makedirs('results', exist_ok=True)

    print("Loading cached data...")
    train_loader = load_qm9_cached(config['root'], 'train')
    val_loader   = load_qm9_cached(config['root'], 'val')

    model = QEGNN(
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        activation=config['activation'],
    ).to(device)

    criterion = UncertaintyLoss(n_tasks=12).to(device)

    all_params = list(model.parameters()) + list(criterion.parameters())
    optimiser  = AdamW(all_params, lr=config['lr_peak'], weight_decay=config['weight_decay'])

    best_val_loss = float('inf')
    train_losses, val_losses = [], []

    for epoch in range(1, config['epochs'] + 1):
        lr = warmup_cosine_lr(
            epoch,
            warmup_epochs=config['warmup_epochs'],
            lr_start=config['lr_start'],
            lr_peak=config['lr_peak'],
            lr_end=config['lr_end'],
            total_epochs=config['epochs'],
        )
        for pg in optimiser.param_groups:
            pg['lr'] = lr

        t0 = time.time()
        train_loss = train_epoch(model, train_loader, criterion, optimiser, device)
        val_loss   = eval_epoch(model, val_loader, criterion, device)
        epoch_time = time.time() - t0

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'criterion_state_dict': criterion.state_dict(),
                'val_loss': best_val_loss,
                'config': config,
            }, 'results/best_model.pt')

        print(f"epoch {epoch:4d} | train {train_loss:.4f} | val {val_loss:.4f} | best {best_val_loss:.4f} | lr {lr:.2e} | {epoch_time:.1f}s")
        torch.cuda.empty_cache()
        mem_mb = torch.cuda.memory_reserved() / 1024**2
        print(f"  GPU mem reserved: {mem_mb:.0f} MB")

    torch.save({
        'train_losses': train_losses,
        'val_losses':   val_losses,
        'config':       config,
    }, 'results/training_curves.pt')

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    return model, criterion


DEFAULT_CONFIG = {
    'hidden_dim':    128,
    'num_layers':    3,
    'dropout':       0.0,
    'activation':    'relu',
    'lr_start':      1e-5,
    'lr_peak':       3e-4,
    'lr_end':        1e-6,
    'warmup_epochs': 10,
    'weight_decay':  1e-5,
    'batch_size':    64,
    'epochs':        50,
    'root':          './qm9_data',
    'device':        'cuda',
}


if __name__ == '__main__':
    train(DEFAULT_CONFIG)
