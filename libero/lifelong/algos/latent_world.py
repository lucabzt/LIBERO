"""One observation embedding and a signed action path to a full-dimensional visual displacement."""
import torch
from torch import nn
from torch.nn import functional as F

P = 128


def path(actions, a, x):
    """The action at i takes i to i+1. For reverse paths read a-1,...,x in that order."""
    dt = x-a
    k = torch.arange(P, device=a.device)
    idx = a[:, None] + torch.where(dt[:, None] > 0, k, -1-k)
    valid = k < dt.abs()[:, None]
    # Read the anchor for padding to avoid even gathering across demonstrations.
    return actions[torch.where(valid, idx, a[:, None])] * valid[..., None], dt


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3*d), nn.GELU(), nn.Linear(3*d, d))

    def forward(self, h):
        b, n, d = h.shape
        q, k, v = self.qkv(self.norm(h)).view(b, n, 3, d//64, 64).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v)
        h = h + self.out(y.transpose(1, 2).reshape(b, n, d))
        return h + self.ff(h)


class World(nn.Module):
    def __init__(self, r=2048, kind="joint", d=192, depth=3, basis=0):
        super().__init__()
        self.kind = kind
        self.path_mode = "full"
        self.r = r
        self.basis = basis
        if basis:
            # lifelong.world_basis_new: the output is coefficients in a shared orthonormal basis of the normalized
            # displacements that grows with every task, as the AR head's (BasisFlowHead); unused directions masked.
            assert kind == "energy"
            self.register_buffer("V", torch.zeros(basis, r))
            self.register_buffer("k", torch.tensor(0))
        self.register_buffer("gain", torch.tensor([1., 1., 1., 6., 6., 6., 1.]))
        if kind == "flat":
            self.net = nn.Sequential(nn.Linear(r+P*7+9+18, 768), nn.LayerNorm(768), nn.SiLU(),
                                     nn.Linear(768, 768), nn.LayerNorm(768), nn.SiLU(), nn.Linear(768, r))
            return
        self.n = 8   # two channel groups per camera and observation time
        self.visual = nn.Linear(r//self.n, d)
        self.motion = nn.Linear(8*7+9+18, d)
        self.pos = nn.Parameter(torch.randn(1, self.n+P//8, d)*0.15)
        self.blocks = nn.Sequential(*[Block(d) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(d*self.n), nn.Linear(d*self.n, 768), nn.SiLU(),
                                  nn.Linear(768, basis or r))
        if kind == "energy":
            # Condition the noise amplitude on the latent and path. Each random draw goes through
            # the full nonlinear output head, allowing correlated variability across both cameras.
            self.amplitude = nn.Sequential(nn.LayerNorm(d*self.n), nn.Linear(d*self.n, 768))
            nn.init.constant_(self.amplitude[-1].bias, -1.5)
        if kind == "flow":
            self.noisy = nn.Linear(r//self.n, d)
            self.time = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
            self.local = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, r//self.n))

    def forward(self, z, actions, dt, prop, noisy=None, time=None, draw_noise=None):
        b = len(z)
        a = actions * self.gain
        sign = dt.sign().float()[:, None]
        integral = a.sum(1)*sign/12
        if self.path_mode == "sequence":
            integral = torch.zeros_like(integral)
        elif self.path_mode == "sum":
            a = torch.zeros_like(a)
        total = torch.cat([integral, sign, dt.abs()[:, None]/32, prop], 1)
        if self.kind == "flat":
            return self.net(torch.cat([z, a.flatten(1), total], 1)).float()
        vis = self.visual(z.view(b, self.n, -1))
        if noisy is not None:
            vis = vis + self.noisy(noisy.view(b, self.n, -1)) + self.time(time)[:, None]
        # Fixed zero-padded groups, each carries duration, direction and integrated command.
        # Padding is deterministic. Each token includes the supplied target proprioception.
        chunks = a.reshape(b, P//8, -1)
        motion = self.motion(torch.cat([chunks, total[:, None].expand(-1, P//8, -1)], -1))
        h = self.blocks(torch.cat([vis, motion], 1) + self.pos.to(vis.dtype))[:, :self.n]
        if self.kind == "energy":
            mu = self.head[:2](h.flatten(1)).float()
            amplitude = F.softplus(self.amplitude(h.flatten(1)).float())
            if draw_noise is not None:
                # Couple student and teacher without changing the energy-score draws.
                return self.out(mu + amplitude*draw_noise)
            def draw():
                return self.out(mu + amplitude*torch.randn_like(mu))
            if self.training:
                return draw(), draw()
            return draw()
        y = self.head(h.flatten(1)).float()
        if noisy is not None:
            y = y + self.local(h).flatten(1).float()
        return y

    def out(self, hidden):
        y = self.head[2:](hidden).float()
        if not self.basis:
            return y
        return (y * (torch.arange(self.basis, device=y.device) < self.k)) @ self.V

    @torch.no_grad()
    def grow(self, d, n):
        """Adds the top n directions of the normalized displacements d (N, r) outside the current span. Their output
        weights start at zero, so the model's predictions do not change. Returns the median relative error of d
        through the grown basis."""
        k = int(self.k)
        n = min(n, self.basis - k)
        r = d - (d @ self.V[:k].T) @ self.V[:k]
        _, _, Vh = torch.linalg.svd(r, full_matrices=False)
        new = Vh[:n] - (Vh[:n] @ self.V[:k].T) @ self.V[:k]
        self.V[k:k + n] = torch.linalg.qr(new.T)[0].T
        self.head[-1].weight[k:k + n] = 0
        self.head[-1].bias[k:k + n] = 0
        self.k.fill_(k + n)
        return ((((d @ self.V.T) @ self.V) - d).norm(dim=1) / d.norm(dim=1)).median().item()

    @staticmethod
    def scale(z, dt):
        # Normalize per camera, independently of any old examples. Attenuate short paths.
        rms = z.view(len(z), 2, -1).square().mean(2, keepdim=True).clamp(min=1e-5).sqrt()
        size = (dt.abs().float()/22).clamp(max=1).sqrt()
        return rms.expand(-1, -1, z.shape[1]//2).reshape_as(z) * (.55*size[:, None])

    def offset(self, z, actions, dt, prop, noise):
        """One differentiable sample in the encoder's units, with prescribed noise."""
        assert self.kind == "energy"
        seed = F.normalize(z.view(len(z), 2, -1), dim=-1).flatten(1)*(self.r//2)**.5
        return self.scale(z, dt)*self(seed, actions, dt, prop, draw_noise=noise)

    def loss(self, z, actions, dt, prop, target, reduce=True):
        scale = self.scale(z, dt)
        seed = F.normalize(z.view(len(z), 2, -1), dim=-1).flatten(1)*(self.r//2)**.5
        delta = (target - z)/scale.clamp(min=.001)
        if self.kind == 'flow':
            eps = torch.randn_like(delta)
            t = torch.rand(len(z), 1, device=z.device)
            velocity = self(seed, actions, dt, prop, eps + t*(delta-eps), t)
            return F.mse_loss(velocity, delta-eps)
        if self.kind == "energy":
            a, b = self(seed, actions, dt, prop)
            def distance(v):
                return (v.square().mean(1)+1e-8).sqrt()
            scores = .5*(distance(a-delta)+distance(b-delta)-distance(a-b))
            return scores.mean() if reduce else scores
        return F.mse_loss(self(seed, actions, dt, prop), delta)

    @torch.no_grad()
    def generate(self, z, actions, dt, prop, steps=8, noise=None):
        seed = F.normalize(z.view(len(z), 2, -1), dim=-1).flatten(1)*(self.r//2)**.5
        if self.kind == 'flow':
            pred = torch.randn_like(seed) if noise is None else noise
            for i in range(steps):
                t = torch.full((len(z), 1), i/steps, device=z.device)
                pred = pred + self(seed, actions, dt, prop, pred, t)/steps
        else:
            pred = self(seed, actions, dt, prop)
        return z + self.scale(z, dt)*pred
