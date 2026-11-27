import os
import sys
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.qe_gnn import QEGNN
from data.dataset_loader import load_qm9_cached


PROP_NAMES = ['dipole', 'polar', 'homo', 'lumo', 'gap', 'r2', 'zpve', 'u0', 'u298', 'h298', 'g298', 'cv']


@torch.no_grad()
def evaluate():
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        device = torch.device('cuda:0')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    checkpoint = torch.load('results/best_model.pt', map_location='cpu')
    config = checkpoint['config']

    model = QEGNN(
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        activation=config['activation'],
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    target_stats = torch.load('configs/target_stats.pt', map_location='cpu')
    mean = target_stats['mean'].to(device)
    std  = target_stats['std'].to(device)

    test_loader = load_qm9_cached(config['root'], 'test')

    all_preds   = []
    all_targets = []

    for batch in tqdm(test_loader, desc='Evaluating'):
        batch = batch.to(device)
        preds, _ = model(batch)
        all_preds.append(preds)
        all_targets.append(batch.y)

    preds_norm   = torch.cat(all_preds,   dim=0)
    targets_norm = torch.cat(all_targets, dim=0)

    preds_original   = preds_norm   * std + mean
    targets_original = targets_norm * std + mean

    mae = (preds_original - targets_original).abs().mean(dim=0)

    print("\n--- MAE per property ---")
    for i, name in enumerate(PROP_NAMES):
        print(f"  {name:8s}: {mae[i].item():.4f}")

    torch.save({
        'mae_per_property': mae.cpu(),
        'prop_names': PROP_NAMES,
    }, 'results/mae_per_property.pt')

    print("\nEvaluation complete. MAE saved to results/mae_per_property.pt")


if __name__ == '__main__':
    evaluate()
