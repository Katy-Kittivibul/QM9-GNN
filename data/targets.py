"""Target transform: per-element energy reference plus standardisation.

    y_model = (y - counts @ refs - mean) / std

`refs` is non-zero only for the total energies (u0, u298, h298, g298), so that the
model learns what atom composition alone does not explain. Everything is fitted on
the training set of one split and saved with that run's checkpoint.
"""
import torch

PROP_NAMES = ['dipole', 'polar', 'homo', 'lumo', 'gap', 'r2',
              'zpve', 'u0', 'u298', 'h298', 'g298', 'cv']
PROP_UNITS = ['D', 'a0^3', 'eV', 'eV', 'eV', 'a0^2',
              'eV', 'eV', 'eV', 'eV', 'eV', 'cal/(mol K)']
ENERGY_IDX = [7, 8, 9, 10]
ELEMENTS = [1, 6, 7, 8, 9]  # H, C, N, O, F


def element_counts(z):
    """Atomic numbers of one molecule [N] -> counts of H, C, N, O, F [5]."""
    counts = torch.stack([(z == element).sum() for element in ELEMENTS])
    if int(counts.sum()) != z.numel():
        raise ValueError(f'unsupported element in {z.tolist()}')
    return counts.double()


class TargetTransform:
    def __init__(self, refs, mean, std):
        self.refs = refs.double()   # [5, 12]
        self.mean = mean.double()   # [12]
        self.std = std.double()     # [12]

    @classmethod
    def fit(cls, counts, y):
        """counts [M, 5] and y [M, 12] for the training molecules only."""
        counts, y = counts.double(), y.double()
        refs = torch.zeros(len(ELEMENTS), y.shape[1], dtype=torch.float64)
        refs[:, ENERGY_IDX] = torch.linalg.lstsq(counts, y[:, ENERGY_IDX]).solution
        residual = y - counts @ refs
        std = residual.std(dim=0)
        if not bool((std > 0).all()):
            raise ValueError('a target is constant in the training set')
        return cls(refs, residual.mean(dim=0), std)

    def transform(self, y, counts):
        """Physical units -> model space."""
        return (y.double() - counts.double() @ self.refs.to(y.device) - self.mean.to(y.device)) \
            / self.std.to(y.device)

    def inverse_mean(self, pred, counts):
        """Model space -> physical units, for targets or predicted means."""
        return pred.double() * self.std.to(pred.device) + self.mean.to(pred.device) \
            + counts.double() @ self.refs.to(pred.device)

    def inverse_var(self, var):
        """Predicted variances scale by std^2; the reference and mean do not shift them."""
        return var.double() * self.std.to(var.device) ** 2

    def state_dict(self):
        return {'refs': self.refs, 'mean': self.mean, 'std': self.std}

    @classmethod
    def from_state_dict(cls, state):
        return cls(state['refs'], state['mean'], state['std'])
