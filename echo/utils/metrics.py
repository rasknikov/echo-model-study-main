import math
import torch
import time

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def project_phases(model):
    for module in model.modules():
        if hasattr(module, "proj_Theta") and hasattr(module, "proj_Phi"):
            for layer in [module.proj_Theta, module.proj_Phi]:
                with torch.no_grad():
                    layer.weight.data = (layer.weight.data + math.pi) % (2 * math.pi) - math.pi
                    if layer.bias is not None:
                        layer.bias.data = (layer.bias.data + math.pi) % (2*math.pi) - math.pi

def tokens_per_second(model, device, block_size, gen_tokens=256):
    model.eval()
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)

    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(gen_tokens):
            idx_cond = idx[:, -block_size:]
            logits = model(idx_cond)
            last_logits = logits[:, -1, :]
            next_idx = torch.argmax(last_logits, dim=-1, keepdim=True)
            idx = torch.cat([idx, next_idx], dim=1)

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return gen_tokens/elapsed