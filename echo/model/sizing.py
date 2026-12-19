from echo.utils.metrics import count_params

def find_d_model(target_params, builder, heads, depth, vocab_size, min_d=32, max_d=512, tol=0.02):
    start_d = ((min_d + heads - 1) // heads) * heads
    best = None
    for d in range(start_d, max_d + 1, heads):
        model = builder(vocab_size, d, depth, heads)
        p = count_params(model)
        diff = abs(p - target_params) / target_params
        if best is None or diff < best[0]:
            best = (diff, d, p)
        if diff <= tol:
            return d, p
    return best[1], best[2]