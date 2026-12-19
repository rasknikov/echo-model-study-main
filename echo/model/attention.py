import torch.nn as nn
import torch
import torch.nn.functional as F

class MultiFreqResonantAttention(nn.Module):
    def __init__(self, dim, num_heads=4, gamma_min=0.5, gamma_max=0.99, gamma_list=None):
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads!")
        
        if gamma_list is None:
            if num_heads == 4:
                gammas = [0.5, 0.8, 0.95, 0.99]
            else:
                gammas = torch.linspace(gamma_min, gamma_max, steps=num_heads).tolist()

        else:
            if len(gamma_list) != num_heads:
                raise ValueError("gamma_list length must match num_heads")
            
            gammas = gamma_list

        for g in gammas:
            if not(0.0 < g < 1.0):
                raise ValueError("all gammas must be in (0, 1)")
            
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.proj_A = nn.Linear(dim, dim)
        self.proj_Theta = nn.Linear(dim, dim)
        self.proj_Phi = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        gammas_t = torch.tensor(gammas, dtype=torch.float32).view(1, num_heads, 1)

        self.register_buffer("gammas", gammas_t)

    def forward(self, x):
        B, T, D = x.shape

        A = F.softplus(self.proj_A(x))
        Theta = self.proj_Theta(x)
        Phi = self.proj_Phi(x)

        A = A.view(B, T, self.num_heads, self.head_dim)
        Theta = Theta.view(B, T, self.num_heads, self.head_dim)
        Phi = Phi.view(B, T, self.num_heads, self.head_dim)

        complex_keys = torch.polar(A, Theta)

        psi = torch.zeros_like(complex_keys[:, 0])
        psi_list = []

        for t in range(T):
            psi = self.gammas * psi + complex_keys[:, t]
            psi_list.append(psi)
        
        psi_causal = torch.stack(psi_list, dim=1)

        complex_queries = torch.polar(torch.ones_like(A), -Phi)
        out = (complex_queries * psi_causal).real
        out = out.reshape(B, T, D)
        return self.out_proj(out)