import torch
import torch.nn.functional as F
from echo.data.batch import get_batch

def estimate_loss(model, data, block_size, batch_size, device, eval_iters):
    model.eval()
    losses = []

    with torch.no_grad():
        for _ in range(eval_iters):
            xb, yb = get_batch(data, block_size, batch_size, device)
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)