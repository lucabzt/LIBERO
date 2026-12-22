"""
Latent dynamics model of one task (lifelong.generator=path): trained once at the end of its task in the latent space of that moment
and then frozen, so it needs no self-replay and does not follow the encoder; lifelong.offset_map=seeds moves its output into the
current encoder's space. A causal transformer runs along the path from a raw seed to its members, forward or backward in time: the
seed's stored latent, then per frame the first two actions of its chunk, its proprio, the change of proprio since the seed and the
direction. It returns the members' offsets to their seed in the main directions of the task's offsets.
Offline test: experiments/2026-12-22_generator_postmortem/old_space_dynamics.py.
"""
import torch
from torch import nn


class PathDynamics(nn.Module):
    def __init__(self, R, P, n_act, length, codes=128, width=128, layers=4):
        super().__init__()
        self.R, self.P, side = R, P, 2 * n_act + 2 * P + 1
        self.seed, self.side = nn.Linear(codes, width), nn.Linear(side, width)
        self.time = nn.Parameter(0.02 * torch.randn(length + 1, width))
        layer = nn.TransformerEncoderLayer(width, 4, 4 * width, 0.0, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm, self.out = nn.LayerNorm(width), nn.Linear(width, codes)
        for name, shape in (("basis", (R, codes)), ("seed_mean", (R,)), ("code_scale", ()), ("seed_scale", ()),
                            ("low_mean", (2 * n_act + P,)), ("low_std", (2 * n_act + P,))):
            self.register_buffer(name, torch.zeros(shape))

    @staticmethod
    def longest(e, members):
        return int((e["dt"][members] * 50).round().abs().max())

    def _low(self, e):
        return torch.cat([e["actions"][:, :2].flatten(1), e["cond"][:, self.R:self.R + self.P]], 1).float()

    def _paths(self, e, members):
        """Seed codes and inputs per path (one per seed and direction) and every member's place (path, column)."""
        s, dt = e["assign"][members], (e["dt"][members] * 50).round().long()
        assert (dt != 0).all() and (members - e["seeds"][s] == dt).all(), "[error] generator=path needs members of a seed of their demo"
        low = (self._low(e) - self.low_mean) / self.low_std
        change = (low[members] - low[e["seeds"][s]])[:, -self.P:]
        inputs = torch.cat([low[members], change, dt.sign()[:, None].float()], 1)
        way, row = torch.unique(s * 2 + (dt < 0).long(), return_inverse=True)
        col = dt.abs() - 1
        X = inputs.new_zeros(len(way), len(self.time) - 1, inputs.shape[1])
        X[row, col] = inputs
        seeds = e["cond"][e["seeds"], : self.R].float()
        return ((seeds - self.seed_mean) @ self.basis / self.seed_scale)[way // 2], X, row, col

    def forward(self, seed, X):
        start = self.seed(seed)[:, None]
        h = torch.cat([start, self.side(X) + start], 1) + self.time[: X.shape[1] + 1]
        mask = torch.triu(torch.full((h.shape[1], h.shape[1]), float("-inf"), device=h.device, dtype=h.dtype), 1)
        return self.out(self.norm(self.body(h, mask=mask)))[:, 1:]

    def fit(self, e, members, steps, seed, lr=1e-3, batch=64):
        """Returns the error on the members relative to the spread of their latents, with the half-precision weights stored."""
        img = e["cond"][:, : self.R].float()
        offset, seeds = img[members] - img[e["seeds"]][e["assign"][members]], img[e["seeds"]]
        dev = img.device
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):  # leaves the run's random numbers alone
            torch.manual_seed(seed)
            self.basis.copy_(torch.pca_lowrank(offset, q=self.basis.shape[1], center=False)[2])
            low = self._low(e)
            self.low_mean.copy_(low.mean(0)); self.low_std.copy_(low.std(0).clamp(min=1e-3))
            self.seed_mean.copy_(seeds.mean(0))
            codes = offset @ self.basis
            self.code_scale.copy_(codes.std()); self.seed_scale.copy_(((seeds - self.seed_mean) @ self.basis).std())
            Z, X, row, col = self._paths(e, members)
            Y, M = X.new_zeros(*X.shape[:2], codes.shape[1]), torch.zeros(X.shape[:2], dtype=torch.bool, device=dev)
            Y[row, col], M[row, col] = codes / self.code_scale, True
            assert int(M.sum()) == len(members), "[error] generator=path: two members on one place of a path"
            opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
            self.train()
            for _ in range(steps):
                i = torch.randperm(len(Z), device=dev)[:batch]
                with torch.autocast(dev.type, torch.bfloat16):
                    out = self(Z[i], X[i])
                loss = (out.float() - Y[i])[M[i]].square().sum(1).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                opt.step(); sched.step()
        for v in self.state_dict().values():
            v.copy_(v.half().float())
        self.eval()
        spread = (img[members] - img[members].mean(0)).square().sum(1).mean()
        return ((self.offsets(e, members) - offset).square().sum(1).mean() / spread).item()

    @torch.no_grad()
    def offsets(self, e, members):
        """The members' offsets to their seed; reads the entry's seed latents, proprio, actions and times, not the members' latents."""
        Z, X, row, col = self._paths(e, members)
        return (self(Z, X)[row, col] * self.code_scale) @ self.basis.T

    def storage_bytes(self):
        return 2 * sum(v.numel() for v in self.state_dict().values())
