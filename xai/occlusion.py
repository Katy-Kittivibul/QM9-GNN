"""Switch one stream off at a time and watch the prediction.

The stream's gate weight is set to zero and the other weights are renormalised. The gate
network still reads all four representations. A model never trained with a stream
switched off, so this measures what the trained model relies on, not what a model
without the stream could learn.
"""
import torch

from model.qe_gnn import STREAM_NAMES


@torch.no_grad()
def occlude(model, batch):
    """Predicted means in model space: full [B, properties] and
    dropped [streams, B, properties], where dropped[k] lacks stream k."""
    streams = model.encode(batch)  # the same for every occlusion
    full = model.decode(streams, batch)[0]
    dropped = []
    for k in range(len(STREAM_NAMES)):
        keep = torch.ones(len(STREAM_NAMES), dtype=torch.bool)
        keep[k] = False
        dropped.append(model.decode(streams, batch, keep)[0])
    return full, torch.stack(dropped)
