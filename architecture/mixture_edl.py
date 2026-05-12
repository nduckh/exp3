import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DempsterEDL(nn.Module):
    """
    Dempster-EDL (CBF) - Mixture of Dirichlet Experts.
    Supports average, product, and selective fusion.
    """
    def __init__(self, backbone: nn.Module, num_classes: int,
                 num_heads: int = 7,
                 lambda_min: float = 0.1,
                 lambda_max: float = 3.5,
                 fusion: str = 'average',
                 fallback_k: int = 2,
                 max_weight: float = 1.0):
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.fusion = fusion
        self.fallback_k = fallback_k
        self.max_weight = max_weight

        # Log-uniform λ (boldness)
        self.prior_lambdas = torch.logspace(
            math.log10(lambda_min),
            math.log10(lambda_max),
            num_heads
        ).tolist()
        
        self.lam_geom = math.exp(sum(math.log(l) for l in self.prior_lambdas) / num_heads)

        # Mixing network: learns π_i from reliability (u and λ)
        self.mixing_net = nn.Sequential(
            nn.Linear(num_heads * 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_heads),
            nn.Softmax(dim=1)                     # π sums to 1
        )

    def forward(self, x: torch.Tensor):
        logits = self.backbone(x)
        e = F.softplus(logits)                    # shared evidence (N, K)

        Ps, us, Ss, bs = [], [], [], []

        for lam in self.prior_lambdas:
            alpha = e + lam
            S = alpha.sum(dim=1)                  # (N,)
            b = e / S.unsqueeze(1)
            u = (self.num_classes * lam) / S
            P = b + (u / self.num_classes).unsqueeze(1)

            Ps.append(P)
            us.append(u)
            Ss.append(S)
            bs.append(b)

        # Reliability features → learned π
        u_stack = torch.stack(us, dim=1)          # (N, M)
        S_stack = torch.stack(Ss, dim=1)

        # Build per-head λ tensor (same for every sample in the batch)
        lam_tensor = torch.tensor(
            self.prior_lambdas, dtype=x.dtype, device=x.device
        ).unsqueeze(0).expand(x.size(0), -1)      # (N, M)
        features = torch.cat([u_stack, lam_tensor], dim=1)   # (N, 2M)

        pi = self.mixing_net(features)            # (N, M)
        n_fused = torch.full((x.size(0),), self.num_heads, device=x.device, dtype=torch.float32)

        # === Fusion ===
        if self.fusion == 'product':
            # Multiplicative fusion
            P_fused = torch.ones_like(Ps[0])
            for i in range(self.num_heads):
                P_fused = P_fused * Ps[i]
            P_fused = P_fused / P_fused.sum(dim=1, keepdim=True)
            u_fused = torch.mean(u_stack, dim=1)
            w = torch.full_like(pi, 1.0 / self.num_heads)
            
        else:
            # Weighted average (Mixture of Experts) - used for 'average', 'selective', etc.
            # Apply max_weight cap if < 1.0
            if self.max_weight < 1.0:
                # Iterate to redistribute excess weight from capped heads to others
                for _ in range(3):
                    excess = (pi - self.max_weight).clamp(min=0).sum(dim=1, keepdim=True)
                    pi = pi.clamp(max=self.max_weight)
                    if excess.sum() < 1e-7: break
                    
                    # Distribute excess to heads that aren't at the cap
                    space = (self.max_weight - pi).clamp(min=0)
                    space_sum = space.sum(dim=1, keepdim=True)
                    pi = pi + (excess * space / (space_sum + 1e-9))
            
            P_stack = torch.stack(Ps, dim=1)
            P_fused = torch.sum(pi.unsqueeze(2) * P_stack, dim=1)
            u_fused = torch.sum(pi * u_stack, dim=1)
            w = pi

        b_fused = (P_fused - (u_fused / self.num_classes).unsqueeze(1)).clamp(min=0)
        opinions = list(zip(Ps, us, bs))

        return P_fused, u_fused, b_fused, opinions, n_fused, w

    def reconstruct_alpha(self, b_fused, u_fused):
        """For DE/MI metrics only"""
        S = (self.num_classes * self.lam_geom) / u_fused.clamp(min=1e-10)
        return (b_fused * S.unsqueeze(1) + self.lam_geom).clamp(min=self.lam_geom)
