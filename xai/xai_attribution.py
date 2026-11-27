import os
import sys
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.qe_gnn import QEGNN
from data.dataset_loader import load_qm9_cached

PROP_NAMES = ['dipole', 'polar', 'homo', 'lumo', 'gap', 'r2', 'zpve',
              'u0', 'u298', 'h298', 'g298', 'cv']
STREAM_NAMES = ['cov', 'conj', 'ncov', 'geom']

EXPECTED = {0: 'geom', 2: 'conj', 3: 'conj', 4: 'conj', 6: 'cov',
            7: 'ncov', 8: 'ncov', 9: 'ncov', 10: 'ncov'}


# ---------------------------------------------------------------------------
# Alpha extraction — per property (model returns alphas [12, N, 4])
# ---------------------------------------------------------------------------

@torch.no_grad()
def _forward_batch(model, batch, device):
    """Returns preds [B,12], alphas [12,N,4], batch_idx [N]."""
    batch = batch.to(device)
    preds, alphas = model(batch)
    return preds.cpu(), alphas.cpu(), batch.batch.cpu()


def collect_alpha_per_property(model, loader, device, max_mols=500):
    """
    Returns prop_alphas: dict[prop_idx -> Tensor[n_mols, 4]]
    Each entry uses the task-specific alpha from the property-conditioned gate.
    """
    prop_alphas = {i: [] for i in range(12)}
    total = 0

    for batch in tqdm(loader, desc='Alpha per property'):
        preds, alphas, batch_idx = _forward_batch(model, batch, device)
        # alphas: [12, N_atoms_in_batch, 4]
        n_mols = int(batch_idx.max().item()) + 1

        for m in range(n_mols):
            mask = (batch_idx == m)
            for prop_idx in range(12):
                mol_alpha = alphas[prop_idx][mask].mean(dim=0)   # [4]
                prop_alphas[prop_idx].append(mol_alpha)
            total += 1
            if total >= max_mols:
                break
        if total >= max_mols:
            break

    return {i: torch.stack(v) for i, v in prop_alphas.items() if v}


def print_alpha_per_property(prop_alphas):
    header = (f"  {'property':10s}  {'alpha_cov':>10}  {'alpha_conj':>10}"
              f"  {'alpha_ncov':>10}  {'alpha_geom':>10}  {'dominant':>10}  {'expected':>10}")
    print("\n=== Alpha per Property (mean over molecules) ===")
    print(header)
    print("  " + "-" * (len(header) - 2))

    for prop_idx in range(12):
        alphas = prop_alphas[prop_idx]           # [n_mols, 4]
        mean = alphas.mean(dim=0)                # [4]
        dominant = STREAM_NAMES[int(mean.argmax())]
        expected = EXPECTED.get(prop_idx, '-')
        match = '✓' if dominant == expected else ('?' if expected == '-' else '✗')
        print(f"  {PROP_NAMES[prop_idx]:10s}  {mean[0]:10.4f}  {mean[1]:10.4f}"
              f"  {mean[2]:10.4f}  {mean[3]:10.4f}"
              f"  {dominant:>10}  {expected:>9}{match}")


# ---------------------------------------------------------------------------
# Integrated Gradients (manual implementation)
# ---------------------------------------------------------------------------

def compute_ig_manual(model, data, task_idx, n_steps=20):
    """
    Manual Integrated Gradients on node features x for a single molecule.
    Avoids Captum's graph-tensor incompatibility.
    Returns ig_attrs [N_atoms, 22].
    """
    model.eval()
    x        = data.x.float()
    baseline = torch.zeros_like(x)

    integrated_grads = torch.zeros_like(x)

    for step in range(n_steps):
        alpha        = step / n_steps
        interpolated = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)

        pred, _ = model.forward_with_x(data, interpolated, task_idx)
        pred    = pred[0, 0]
        pred.backward()

        integrated_grads = integrated_grads + interpolated.grad.detach() / n_steps

    return (integrated_grads * (x - baseline)).detach().cpu()


def collect_ig_attrs(model, loader, device, target_indices, max_mols=50, n_steps=20):
    """IG attributions per molecule for each target index. Reports success count."""
    ig_results = {idx: [] for idx in target_indices}
    success    = {idx: 0  for idx in target_indices}
    count = 0

    for batch in tqdm(loader, desc='IG attribution'):
        data_list = batch.to_data_list()
        for data in data_list:
            data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)
            data = data.to(device)
            for idx in target_indices:
                try:
                    attrs = compute_ig_manual(model, data, idx, n_steps=n_steps)
                    ig_results[idx].append(attrs)
                    success[idx] += 1
                except Exception as e:
                    ig_results[idx].append(None)
            count += 1
            if count >= max_mols:
                break
        if count >= max_mols:
            break

    print(f"\nIG: attempted {count} molecules")
    for idx in target_indices:
        print(f"  {PROP_NAMES[idx]:8s}: {success[idx]}/{count} succeeded")

    return ig_results


def print_ig_summary(ig_results):
    print("\n=== IG Summary (mean |attr| per node feature, top-3 dims) ===")
    for idx, attrs_list in ig_results.items():
        valid = [a for a in attrs_list if a is not None]
        if not valid:
            print(f"  {PROP_NAMES[idx]:8s}: no valid attributions")
            continue
        mean_abs = torch.stack([a.abs().mean(dim=0) for a in valid]).mean(dim=0)
        top  = mean_abs.topk(3)
        dims = top.indices.tolist()
        vals = [f"{v:.4f}" for v in top.values.tolist()]
        print(f"  {PROP_NAMES[idx]:8s} (idx {idx}): top dims {dims} → {vals}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        device = torch.device('cuda:0')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    ckpt = torch.load('results/best_model.pt', map_location='cpu')
    config = ckpt['config']
    model = QEGNN(
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        activation=config['activation'],
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Model loaded (best val loss: {ckpt['val_loss']:.4f}, epoch {ckpt['epoch']})")

    test_loader = load_qm9_cached(config['root'], 'test')

    # --- Alpha per property (task-specific gate) ---
    prop_alphas = collect_alpha_per_property(model, test_loader, device, max_mols=500)
    print_alpha_per_property(prop_alphas)

    # --- IG for key properties: dipole(0), homo(2), lumo(3), gap(4), zpve(6) ---
    ig_target_indices = [0, 2, 3, 4, 6]
    ig_results = collect_ig_attrs(model, test_loader, device,
                                  ig_target_indices, max_mols=50, n_steps=20)
    print_ig_summary(ig_results)

    os.makedirs('results', exist_ok=True)
    torch.save({
        'prop_alphas':       {i: prop_alphas[i] for i in range(12)},
        'ig_results':        {idx: ig_results[idx] for idx in ig_target_indices},
        'prop_names':        PROP_NAMES,
        'ig_target_indices': ig_target_indices,
    }, 'results/xai_results.pt')
    torch.save(prop_alphas, 'results/alpha_per_property.pt')
    torch.save(prop_alphas, 'results/alpha_per_property_dim128.pt')
    print("\nXAI results saved to results/xai_results.pt")


if __name__ == '__main__':
    main()
