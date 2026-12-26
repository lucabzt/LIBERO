import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from libero.lifelong.algos import patch_replay, world_replay
from libero.lifelong.algos.base import Sequential
from libero.lifelong.algos.er import ER, merge_datas
from libero.lifelong.algos.offset_generator import (OffsetGenerator, ResMLP, SharedOffsetGenerator, flow_sample,
                                                    smooth_action_chunks, time_emb)
from libero.lifelong.algos.path_dynamics import PathDynamics
from libero.lifelong.algos.rand_er import EndlessRandomSampler


def kmeans_medoids(X, k, generator, iters=50, n_init=3):
    """k-means++ / Lloyd on the GPU; the sample nearest to each centroid (unique indices, CPU)."""
    best_inertia, best_C = math.inf, None
    n = X.shape[0]
    for _ in range(n_init):
        first = int(torch.randint(n, (1,), generator=generator))
        idx = [first]
        d2 = ((X - X[first]) ** 2).sum(1)
        for _ in range(1, k):
            p = (d2 / d2.sum()).double().cpu()
            i = int(torch.multinomial(p, 1, generator=generator))
            idx.append(i)
            d2 = torch.minimum(d2, ((X - X[i]) ** 2).sum(1))
        C = X[idx].clone()
        for _ in range(iters):
            lab = torch.cdist(X, C).argmin(1)
            sums = torch.zeros_like(C).index_add_(0, lab, X)
            cnt = torch.bincount(lab, minlength=k).unsqueeze(1)
            C = torch.where(cnt > 0, sums / cnt.clamp(min=1), C)
        inertia = torch.cdist(X, C).min(1).values.pow(2).sum().item()
        if inertia < best_inertia:
            best_inertia, best_C = inertia, C
    return torch.unique(torch.cdist(best_C, X).argmin(1)).cpu()


def ridge_to_identity(X, Y, alpha=1.0):
    """W minimizing ||X W - Y||^2 + lam ||W - I||^2, lam = alpha * mean eigenvalue of X^T X."""
    XtX = X.T @ X
    lam = alpha * torch.trace(XtX) / XtX.shape[0]
    eye = torch.eye(XtX.shape[0], device=X.device, dtype=X.dtype)
    return torch.linalg.solve(XtX + lam * eye, X.T @ Y + lam * eye)


def demo_and_time(dataset):
    """(demo number, timestep) of every sample of a SequenceVLDataset (robomimic index maps)."""
    sd = dataset.sequence_dataset
    demo_no = {d: k for k, d in enumerate(sd.demos)}
    demo, ts = [], []
    for i in range(len(sd)):
        d = sd._index_to_demo_id[i]
        demo.append(demo_no[d])
        ts.append(i - sd._demo_id_to_start_indices[d])
    return torch.tensor(demo), torch.tensor(ts)


def temporal_seeds(demo, ts, n_seeds, stagger=False):
    """
    n_seeds seeds spread over the demos in proportion to their length; one per equal contiguous segment of its demo,
    the middle frame, or with stagger=True at relative position (k + 0.5) / n_demos of the segment in demo k, so that
    across the demos the seeds cover all phases of the task evenly (at 1% each demo gets one seed: middle frames never
    show the start of a task, ss10_t1_er_rr2). Returns seed indices and the segment (seed) of every sample.
    """
    n_demo = int(demo.max()) + 1
    lens = torch.bincount(demo, minlength=n_demo).float()
    per = torch.clamp(torch.round(lens / lens.sum() * n_seeds), min=1).long()
    seeds, assign = [], torch.empty_like(demo)
    start = 0
    for k in range(n_demo):
        L, m = int(lens[k]), int(per[k])
        seg = torch.clamp((torch.arange(L) * m) // L, max=m - 1)
        phase = (k + 0.5) / n_demo if stagger else 0.5
        for q in range(m):
            idx = torch.nonzero(seg == q).squeeze(1)
            seeds.append(start + int(idx[min(int(phase * len(idx)), len(idx) - 1)]))
            assign[start + idx] = len(seeds) - 1
        start += L
    return torch.tensor(seeds), assign


def paired_seeds(demo, ts, n_seeds, per_demo=2):
    """
    per_demo seeds per demo (two: a pair), 1 / per_demo of a demo apart, in n_seeds // per_demo demos spread evenly over
    the dataset (all demos when the budget allows): the i-th chosen demo gets seeds at relative positions r_i + m / per_demo
    (m < per_demo) with r_i = (i + 0.5) / (per_demo D), so across the demos the raw seeds cover every phase of the task
    evenly, and every covered demo holds raw seed pairs as current-space supervision of the old task in both directions.
    Samples of a covered demo are assigned to the nearest seed of their demo (at most about 1 / (2 per_demo) of a demo
    away); samples of the other demos get assign -1 (not replayed).
    """
    n_demo = int(demo.max()) + 1
    lens = torch.bincount(demo, minlength=n_demo)
    starts = torch.cumsum(lens, 0) - lens
    n_cover = max(1, min(n_demo, n_seeds // per_demo))
    chosen = torch.linspace(0, n_demo - 1, n_cover).round().long().unique()
    seeds, assign = [], torch.full_like(demo, -1)
    for i, k in enumerate(chosen.tolist()):
        r = (i + 0.5) / (per_demo * len(chosen))
        frames = ((torch.tensor([r + m / per_demo for m in range(per_demo)]) * (int(lens[k]) - 1)).round().long()).unique()
        first = len(seeds)
        seeds += (int(starts[k]) + frames).tolist()
        t = torch.arange(int(lens[k]))
        assign[int(starts[k]) + t] = first + (t[:, None] - frames[None]).abs().argmin(1)
    return torch.tensor(seeds), assign


def fill_seeds(demo, seeds, n_extra):
    """
    lifelong.seed_fill: keeps the given seeds and adds up to n_extra more where they help most. Each extra seed goes to
    the demo, and the frame in it, that lowers the demo's largest distance from a frame to its nearest seed the most,
    one at a time. Where no single seed can lower it any more (a demo's longest gap occurs twice), the demo with the
    largest distance gets a seed in one of its longest gaps, so that the budget is always used (until 2026-12-25 the
    filling stopped there: 2.5-3.4% instead of 5% on Goal; at 1% only task 8 of Long, 0.83%). Every sample of a demo
    with seeds is assigned to its nearest seed, the others get -1.
    """
    n_demo = int(demo.max()) + 1
    lens = torch.bincount(demo, minlength=n_demo)
    starts = torch.cumsum(lens, 0) - lens
    per_demo = {k: (seeds[demo[seeds] == k] - starts[k]).tolist() for k in demo[seeds].unique().tolist()}

    def best_addition(frames, n):
        t = torch.arange(n)
        current = (t[:, None] - torch.tensor(frames)[None]).abs().min(1).values
        worst = torch.minimum(current[:, None], (t[:, None] - t[None]).abs()).max(0).values
        candidate = int(worst.argmin())
        return int(current.max()) - int(worst[candidate]), candidate

    def split_longest_gap(frames, n):
        """the frame that shortens one of the longest gaps and lowers the mean distance most"""
        t = torch.arange(n)
        current = (t[:, None] - torch.tensor(frames)[None]).abs().min(1).values
        far = int(current.argmax())
        near = (t - far).abs() < current.max()
        mean = torch.minimum(current[:, None], (t[:, None] - t[None]).abs()).float().mean(0)
        return int(torch.where(near, mean, torch.inf).argmin())

    def largest_distance(k):
        t = torch.arange(int(lens[k]))
        return int((t[:, None] - torch.tensor(per_demo[k])[None]).abs().min(1).values.max())

    gains = {k: best_addition(f, int(lens[k])) for k, f in per_demo.items()}
    for _ in range(n_extra):
        k = max(gains, key=lambda d: gains[d][0])
        new = gains[k][1]
        if gains[k][0] <= 0:
            k = max(per_demo, key=largest_distance)
            if largest_distance(k) == 0:
                break
            new = split_longest_gap(per_demo[k], int(lens[k]))
        per_demo[k].append(new)
        gains[k] = best_addition(per_demo[k], int(lens[k]))
    out, assign = [], torch.full_like(demo, -1)
    for k, frames in sorted(per_demo.items()):
        frames = torch.tensor(sorted(frames))
        first = len(out)
        out += (int(starts[k]) + frames).tolist()
        t = torch.arange(int(lens[k]))
        assign[int(starts[k]) + t] = first + (t[:, None] - frames[None]).abs().argmin(1)
    return torch.tensor(out), assign


def staggered_pair_seeds(demo, ts, n_seeds):
    """
    One seed per demo at relative position (k + 0.5) / n_demos of demo k (as temporal_seeds with stagger: across the
    demos the raw buffer covers every phase of the task evenly), then a second seed at the opposite phase (+ 0.5 mod 1)
    for demos spread evenly over the dataset until n_seeds is used: every demo is replayed, and most demos hold a long
    seed pair for the generator's old-task supervision in both directions. Every sample is assigned to the nearest seed
    of its demo.
    """
    n_demo = int(demo.max()) + 1
    lens = torch.bincount(demo, minlength=n_demo)
    starts = torch.cumsum(lens, 0) - lens
    phase = (torch.arange(n_demo) + 0.5) / n_demo
    first = starts + (phase * (lens - 1)).round().long()
    n_second = min(max(n_seeds - n_demo, 0), n_demo)
    chosen = torch.linspace(0, n_demo - 1, n_second).round().long().unique() if n_second > 0 else torch.zeros(0, dtype=torch.long)
    second = starts[chosen] + (((phase[chosen] + 0.5) % 1) * (lens[chosen] - 1)).round().long()
    seeds = torch.cat([first, second]).sort().values
    assign, seed_demo = torch.empty_like(demo), demo[seeds]
    for k in range(n_demo):
        frames = torch.nonzero(demo == k).squeeze(1)
        own = torch.nonzero(seed_demo == k).squeeze(1)
        assign[frames] = own[(frames[:, None] - seeds[own][None]).abs().argmin(1)]
    return seeds, assign


def trajectory_seeds(demo, ts, n_seeds, spacing):
    """
    n_seeds seeds every `spacing` frames along whole demos (frames 0, spacing, 2 * spacing, ...), demo after demo, the
    demos taken evenly spread over the dataset until the budget is used: few demos, but each covered over its whole
    length, and neighbouring seeds `spacing` frames apart give exact old-task pairs for an autoregressive generator.
    Members: samples of covered demos less than `spacing` frames from a seed, assigned to the nearest one (at most
    spacing / 2 away, the tail after the last seed up to spacing - 1); all other samples get assign -1 (not replayed).
    """
    n_demo = int(demo.max()) + 1
    lens = torch.bincount(demo, minlength=n_demo)
    starts = torch.cumsum(lens, 0) - lens
    per_demo = (lens + spacing - 1) // spacing
    n_cover = max(1, round(n_seeds / per_demo.float().mean().item()))
    order = torch.linspace(0, n_demo - 1, min(n_cover, n_demo)).round().long().unique()
    seeds, assign = [], torch.full_like(demo, -1)
    for k in order.tolist():
        if len(seeds) >= n_seeds:
            break
        frames = torch.arange(0, int(lens[k]), spacing)[: n_seeds - len(seeds)]
        first = len(seeds)
        seeds += (int(starts[k]) + frames).tolist()
        t = torch.arange(int(lens[k]))
        dist, nearest = (t[:, None] - frames[None]).abs().min(1)
        near = dist < spacing  # a demo cut off by the budget keeps only the frames near its seeds
        assign[int(starts[k]) + t[near]] = first + nearest[near]
    return torch.tensor(seeds), assign


def grid_seeds(demo, ts, n_seeds, spacing):
    """
    Seeds on a grid along whole demos: frames 0, spacing, 2 spacing, ... and always the demo's last frame (spacing 0:
    first and last frame only), whole demos only, taken evenly spread over the dataset while the budget allows. Every
    other frame of a covered demo lies between two seeds of its demo (drift_compensation=lerp_grad) and is assigned to
    the nearer one; samples of the other demos get assign -1 (not replayed).
    """
    n_demo = int(demo.max()) + 1
    lens = torch.bincount(demo, minlength=n_demo)
    starts = torch.cumsum(lens, 0) - lens
    ends = [torch.arange(0, int(L) - 1, spacing) if spacing > 0 else torch.tensor([0]) for L in lens]
    grids = [torch.cat([g, torch.tensor([int(L) - 1])]) for g, L in zip(ends, lens)]
    n_cover = max(1, min(n_demo, int(n_seeds / sum(len(g) for g in grids) * n_demo)))
    seeds, assign = [], torch.full_like(demo, -1)
    for k in torch.linspace(0, n_demo - 1, n_cover).round().long().unique().tolist():
        if len(seeds) + len(grids[k]) > n_seeds:
            continue
        first = len(seeds)
        seeds += (int(starts[k]) + grids[k]).tolist()
        t = torch.arange(int(lens[k]))
        assign[int(starts[k]) + t] = first + (t[:, None] - grids[k][None]).abs().argmin(1)
    return torch.tensor(seeds), assign


def with_partners(anchors, demo, k, delta, generator):
    """
    anchors plus a partner `delta` frames after (near the demo's end: before) randomly chosen anchors in the same demo,
    until k seeds: raw same-demo pairs at the generator's step (current-space supervision), every partner raw as well.
    """
    taken = torch.zeros(len(demo), dtype=torch.bool)
    taken[anchors] = True
    partners = []
    for a in anchors[torch.randperm(len(anchors), generator=generator)].tolist():
        if len(anchors) + len(partners) >= k:
            break
        for p in (a + delta, a - delta):
            if 0 <= p < len(demo) and demo[p] == demo[a] and not taken[p]:
                taken[p] = True
                partners.append(p)
                break
    return torch.cat([anchors, torch.tensor(partners, dtype=torch.long)]).unique().sort().values


def demo_assign(demo, seeds):
    """Every sample's nearest seed (index into seeds) in time within its own demo; -1 where the demo has no seed."""
    assign = torch.full((len(demo),), -1, dtype=torch.long)
    seed_demo = demo[seeds]
    for d in seed_demo.unique().tolist():
        frames = torch.nonzero(demo == d).squeeze(1)
        own = torch.nonzero(seed_demo == d).squeeze(1)
        assign[frames] = own[(frames[:, None] - seeds[own][None]).abs().argmin(1)]
    return assign


def facility_seeds(X, demo, k, cross_demo_cost=10.0, time_cost=0.2):
    """
    Greedy facility location: k seeds minimizing the sum over all samples of the cost to their cheapest seed, cost(x, s)
    = |X(x) - X(s)|^2 / (2 * total variance) + cross_demo_cost if x and s are in different demos, else time_cost *
    |t(x) - t(s)| / 100 (samples of a demo are consecutive, so index distance = time distance). A large cross_demo_cost
    gives every demo a seed first and places each where its own demo's frames are cheapest to reach.
    """
    lat = X.float()
    scale = 2 * (lat - lat.mean(0)).pow(2).sum(1).mean()
    cost = torch.cdist(lat, lat).pow(2) / scale
    d = demo.to(lat.device)
    idx = torch.arange(len(d), device=lat.device)
    same = d[:, None] == d[None]
    cost += torch.where(same, time_cost * (idx[:, None] - idx[None]).abs().float() / 100,
                        torch.full_like(cost, cross_demo_cost))
    del same
    best = torch.full((len(d),), cost.max().item() + cross_demo_cost + 1, device=lat.device)
    seeds = []
    for _ in range(k):
        gain = (best[None] - cost).clamp(min=0).sum(1)
        if seeds:
            gain[torch.tensor(seeds, device=lat.device)] = -1
        s = int(gain.argmax())
        seeds.append(s)
        best = torch.minimum(best, cost[s])
    return torch.tensor(sorted(seeds))


def hybrid_assign(X, demo, seeds, reach=None):
    """
    The nearest seed of the sample's own demo where there is one within `reach` frames (None: any distance), else the
    nearest seed in latent space (any demo).
    """
    own = demo_assign(demo, seeds.cpu()).to(X.device)
    latent = torch.cdist(X, X[seeds]).argmin(1)
    idx = torch.arange(len(demo), device=X.device)
    use_own = own >= 0
    if reach is not None:
        use_own &= (idx - seeds[own.clamp(min=0)]).abs() <= reach
    return torch.where(use_own, own, latent)


class Indexed(torch.utils.data.Dataset):
    """A dataset whose samples also carry their index (seed_index)."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        data = self.dataset[i]
        data["seed_index"] = torch.tensor(i, dtype=torch.long)
        return data


class OneImage(torch.utils.data.Dataset):
    """lifelong.seed_one_image: raw seeds of which only the images of the newest observation step are stored; the earlier
    steps show them again (their latents get the stored difference on top, SeedDriftER._seed_step_diffs)."""

    def __init__(self, dataset, rgb_keys, n_obs):
        self.dataset, self.rgb_keys, self.n_obs = dataset, rgb_keys, n_obs

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        data = dict(self.dataset[i])
        data["obs"] = dict(data["obs"])
        for k in self.rgb_keys:
            v = data["obs"][k]
            v = v.clone() if torch.is_tensor(v) else v.copy()
            v[: self.n_obs - 1] = v[self.n_obs - 1]
            data["obs"][k] = v
        return data


def step_actions(dataset):
    """Action of every sample's own time step (the first action of its chunk), (N, ac_dim), from the demos' arrays."""
    sd = dataset.sequence_dataset
    out = torch.cat([torch.as_tensor(sd.get_dataset_for_ep(d, "actions"), dtype=torch.float32) for d in sd.demos])
    assert len(out) == len(dataset), (len(out), len(dataset))
    return out


def action_paths(steps, i, j, length):
    """
    Actions from the earlier of the frames i and j up to the later one (exclusive, chronological), zero-padded or cut
    to length steps: (B, length, ac_dim) for index tensors i, j into steps (same demo).
    """
    lo, n = torch.minimum(i, j), (j - i).abs().clamp(max=length)
    k = torch.arange(length, device=i.device)
    idx = (lo[:, None] + k[None]).clamp(max=len(steps) - 1)
    return steps[idx] * (k[None] < n[:, None])[..., None]


class WithPartner(torch.utils.data.Dataset):
    """
    Current-task samples with a partner sample of the same demo (lifelong.latent_pred_weight): 1..max_dt steps later,
    or with signed=True up to max_dt steps before or after. data["partner"] = {"obs": its observations, "dt": signed
    steps}, with path_len > 0 also "path", the actions between the two frames (action_paths). dt 0 (partner = the
    sample) when no other step of the demo is in range. shape_dt > 0: a second partner 1..shape_dt steps later,
    data["shape_partner"] = {"obs", "dt"} (lifelong.latent_shape_weight).
    """

    def __init__(self, dataset, max_dt, signed=False, path_len=0, shape_dt=0):
        self.dataset, self.max_dt, self.signed, self.path_len = dataset, max_dt, signed, path_len
        self.shape_dt = shape_dt
        demo, ts = demo_and_time(dataset)
        demo_len = torch.bincount(demo)
        self.steps_left = demo_len[demo] - 1 - ts
        self.steps_before = ts
        self.steps = step_actions(dataset) if path_len > 0 else None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        data = self.dataset[i]
        hi = min(self.max_dt, int(self.steps_left[i]))
        lo = -min(self.max_dt, int(self.steps_before[i])) if self.signed else 1
        choices = [d for d in range(lo, hi + 1) if d != 0]
        dt = choices[int(torch.randint(len(choices), (1,)))] if choices else 0
        data["partner"] = {"obs": self.dataset[i + dt]["obs"], "dt": torch.tensor(dt, dtype=torch.long),
                           "index": torch.tensor(i, dtype=torch.long)}
        if self.path_len > 0:
            data["partner"]["path"] = action_paths(self.steps, torch.tensor([i]), torch.tensor([i + dt]), self.path_len)[0]
        if self.shape_dt > 0:
            hi = min(self.shape_dt, int(self.steps_left[i]))
            near = int(torch.randint(1, hi + 1, (1,))) if hi >= 1 else 0
            data["shape_partner"] = {"obs": self.dataset[i + near]["obs"], "dt": torch.tensor(near, dtype=torch.long)}
        return data


class WithNeighbor(torch.utils.data.Dataset):
    """Seed replay samples (seed_index) with the observations of a neighbouring seed of their demo (neighbor_obs)."""

    def __init__(self, seeds, neighbors):
        self.seeds, self.neighbors = seeds, neighbors

    def __len__(self):
        return len(self.seeds)

    def __getitem__(self, i):
        data = self.seeds[i]
        data["seed_index"] = torch.tensor(i, dtype=torch.long)
        data["neighbor_obs"] = self.neighbors[i]["obs"]
        return data


class WithSeedPartner(torch.utils.data.Dataset):
    """
    Seed replay samples (seed_index) with the observations of a random other seed of their demo (neighbor_obs,
    neighbor_index), drawn anew every time: all seed pairs of a demo, both directions (latent_pred_ar_len).
    """

    def __init__(self, seeds, partners):
        self.seeds, self.partners = seeds, partners  # partners[i]: indices into seeds, same demo

    def __len__(self):
        return len(self.seeds)

    def __getitem__(self, i):
        data = self.seeds[i]
        p = self.partners[i]
        k = p[int(torch.randint(len(p), (1,)))] if len(p) else i
        data["seed_index"] = torch.tensor(i, dtype=torch.long)
        data["neighbor_index"] = torch.tensor(k, dtype=torch.long)
        data["neighbor_obs"] = self.seeds[k]["obs"]
        return data


class WithNeighborSeeds(torch.utils.data.Dataset):
    """
    Seed replay samples (seed_index) with the observations of the previous and the next seed of their demo (prev_obs,
    next_obs; the seed itself at a demo's ends): drift_compensation=lerp_grad.
    """

    def __init__(self, seeds, prev, nxt):
        self.seeds, self.prev, self.nxt = seeds, prev, nxt

    def __len__(self):
        return len(self.seeds)

    def __getitem__(self, i):
        data = self.seeds[i]
        data["seed_index"] = torch.tensor(i, dtype=torch.long)
        data["prev_obs"] = self.seeds[int(self.prev[i])]["obs"]
        data["next_obs"] = self.seeds[int(self.nxt[i])]["obs"]
        return data


class LatentHead(nn.Module):
    """Predicts the image latent offset F(x) - F(s) of a partner x of s (lifelong.latent_pred_weight)."""

    def __init__(self, d_in, d_out, width, blocks=3):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                                   nn.Linear(width, width)) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d_out))
        # starts at offset 0: a random initial output, divided by the tiny latent variance of a fresh encoder, gave a
        # first-step loss of ~670 that would steer the encoder
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class FlowOffsetHead(nn.Module):
    """
    Conditional rectified flow of the image latent offset F(x) - F(s) (lifelong.latent_pred_head=flow): ResMLP velocity
    field on [noisy offset, time embedding] given the condition; offsets divided by a running scale (std, momentum 0.99).
    Output layer zero-initialized (velocity 0 at the start).
    """

    def __init__(self, R, d_cond, width):
        super().__init__()
        self.net = ResMLP(R + 32, d_cond, R, width)
        nn.init.zeros_(self.net.out[1].weight)
        nn.init.zeros_(self.net.out[1].bias)
        self.register_buffer("scale", torch.tensor(0.0))

    def loss(self, c, y):
        with torch.no_grad():
            s = y.detach().std()
            self.scale.copy_(s if self.scale == 0 else 0.99 * self.scale + 0.01 * s)
        y = y / self.scale.clone()  # several loss calls per step update the buffer in place
        z = torch.randn_like(y)
        t = torch.rand(len(y), device=y.device)
        xt = (1 - t[:, None]) * z + t[:, None] * y
        v = self.net(torch.cat([xt, time_emb(t)], 1), c)
        return ((v - (y - z)) ** 2).mean()

    @torch.no_grad()
    def sample(self, c, n_steps, generator=None):
        return flow_sample(self, c, self.net.out[1].out_features, n_steps, generator) * self.scale

    def _cond(self, c):  # flow_sample calls model._cond
        return c


class BasisFlowHead(FlowOffsetHead):
    """
    FlowOffsetHead that generates in one shared orthonormal basis of the offsets instead of the full latent
    (lifelong.latent_pred_basis_new): at the end of every task the basis grows by the top directions of the new task's
    offsets outside its current span; earlier directions never change, so every task keeps its coordinates and all
    tasks share them. Room for k_max directions, the unused ones masked out. Same interface as FlowOffsetHead: loss and
    sample take and return offsets in latent space. The 2048-d default latent needs a bottleneck (raw offsets 1.43 of
    the seed distance, one PCA basis 0.56; experiments/04_flow_generator_softmax_encoder/2026-11-27_generator_context_study pca_study.py), and a basis fit
    on the first task alone loses ~70% of later tasks' offsets.
    """

    def __init__(self, R, d_cond, width, k_max):
        super().__init__(k_max, d_cond, width)
        self.register_buffer("V", torch.zeros(k_max, R))
        self.register_buffer("k", torch.tensor(0))

    @torch.no_grad()
    def grow(self, d, n):
        """Adds the top n directions of the offsets d (N, R) outside the current span."""
        k = int(self.k)
        n = min(n, len(self.V) - k)
        r = d - (d @ self.V[:k].T) @ self.V[:k]
        _, _, Vh = torch.linalg.svd(r, full_matrices=False)
        new = Vh[:n] - (Vh[:n] @ self.V[:k].T) @ self.V[:k]
        self.V[k:k + n] = torch.linalg.qr(new.T)[0].T
        self.k.fill_(k + n)
        return ((((d @ self.V.T) @ self.V) - d).norm(dim=1) / d.norm(dim=1)).median().item()

    def _mask(self, device):
        return (torch.arange(len(self.V), device=device) < self.k).float()

    def loss(self, c, y):
        if int(self.k) == 0:
            return torch.zeros((), device=c.device)
        mask = self._mask(c.device)
        y = y @ self.V.T
        with torch.no_grad():
            s = y[:, : int(self.k)].detach().std()
            self.scale.copy_(s if self.scale == 0 else 0.99 * self.scale + 0.01 * s)
        y = y / self.scale.clone()
        z = torch.randn_like(y) * mask
        t = torch.rand(len(y), device=y.device)
        xt = (1 - t[:, None]) * z + t[:, None] * y
        v = self.net(torch.cat([xt, time_emb(t)], 1), c)
        return (((v - (y - z)) ** 2) * mask).sum() / (len(y) * int(self.k))

    @torch.no_grad()
    def sample(self, c, n_steps, generator=None):
        if int(self.k) == 0:
            return torch.zeros(len(c), self.V.shape[1], device=c.device)
        mask = self._mask(c.device)
        x = torch.randn((len(c), len(self.V)), device=c.device, generator=generator) * mask
        for step in range(n_steps):
            t = torch.full((len(c),), step / n_steps, device=c.device)
            x = x + self.net(torch.cat([x, time_emb(t)], 1), c) * mask / n_steps
        return (x * self.scale) @ self.V


class BridgeHead(nn.Module):
    """
    lifelong.bridge: the latent of a frame x between two raw seeds e1 < e2 of its demo as the interpolation of the two
    seed latents plus a correction (coordinates in the flow head's offset basis), from a transformer over the steps
    e1 -> x and x -> e2 (action, proprio of the step's frame and of the next) queried by both seed latents, the frame's
    proprio, its position tau and the gap. Offline (experiments/05_ar_latent_dynamics/2026-12-13_spatial_ar_forgetting, two_kin_study.py) the
    best replay after the encoder moved: 0.82 vs 1.00 for the interpolation alone, one-seed models ~1.0-1.1.
    """

    def __init__(self, R, P, A, k_max, side, d=192, layers=2, width=1024):
        super().__init__()
        self.side = side
        self.tok = nn.Linear(A + 2 * P, d)
        self.pos = nn.Parameter(torch.randn(2, side, d) * 0.02)
        self.query = nn.Linear(2 * R + P + 2, d)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.Linear(2 * R + P + 2 + d, width), nn.SiLU(), nn.LayerNorm(width),
                                  nn.Linear(width, width), nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, k_max))
        nn.init.zeros_(self.head[-1].weight)  # starts as the interpolation
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("scale", torch.tensor(1.0))

    def _side(self, prop, steps, a, b):
        k = torch.arange(self.side, device=a.device)
        dt = b - a
        idx = torch.where(dt[:, None] > 0, a[:, None] + k, a[:, None] - 1 - k).clamp(0, len(prop) - 1)
        nxt = torch.where(dt[:, None] > 0, idx + 1, idx).clamp(0, len(prop) - 1)
        return torch.cat([steps[idx], prop[idx], prop[nxt]], 2), k[None] < dt.abs()[:, None]

    def forward(self, z1, z2, prop, steps, e1, e2, x):
        left, m_left = self._side(prop, steps, e1, x)
        right, m_right = self._side(prop, steps, x, e2)
        tokens = torch.cat([self.tok(left) + self.pos[0], self.tok(right) + self.pos[1]], 1)
        ctx = torch.cat([z1, z2, prop[x], ((x - e1).float() / (e2 - e1).float())[:, None],
                         (e2 - e1).float()[:, None] / self.side], 1)
        pad = torch.cat([torch.zeros_like(m_left[:, :1]), ~m_left, ~m_right], 1)
        h = self.enc(torch.cat([self.query(ctx)[:, None], tokens], 1), src_key_padding_mask=pad)
        return self.head(torch.cat([ctx, h[:, 0]], 1)) * self.scale

    def latent(self, z1, z2, prop, steps, e1, e2, x, V):
        """The frame's latent: interpolation plus the correction in the first len(V) basis directions V."""
        return lerp(z1, z2, e1, e2, x) + self(z1, z2, prop, steps, e1, e2, x)[:, :len(V)] @ V


def fit_seed_map(old, new, ridge, neighbours=5, block=512):
    """
    Map of latent differences from the encoder F_j that stored them to the current one, fitted on the task's raw seeds
    only, which exist in both spaces (old: F_j(s), new: F_t(s), both without augmentation): one scale per block of
    dimensions (camera and time step) from every seed and its nearest seeds, because offsets are short and the encoder
    is not linear, plus a ridge regression of what the scales leave (relative strength ridge, dual form: few seeds, 2048
    dimensions). Returns (scale, X, A): d -> d * scale + (d X^T) A.
    """
    n = len(old)
    k = min(neighbours, n - 1)
    nn_ = (torch.cdist(old, old) + 1e9 * torch.eye(n, device=old.device)).topk(k, largest=False).indices
    p, q = old[:, None] - old[nn_], new[:, None] - new[nn_]
    scale = torch.cat([((p[..., i: i + block] * q[..., i: i + block]).sum()
                        / (p[..., i: i + block] ** 2).sum().clamp(min=1e-8)).expand(min(block, old.shape[1] - i))
                       for i in range(0, old.shape[1], block)])
    X, Y = old - old.mean(0), new - new.mean(0)
    K = X @ X.T
    A = torch.linalg.solve(K + ridge * K.trace() / n * torch.eye(n, device=K.device, dtype=K.dtype), Y - X * scale)
    return scale, X, A


def lerp(z1, z2, e1, e2, x):
    return z1 + ((x - e1).float() / (e2 - e1).float())[:, None] * (z2 - z1)


class SeedCache:
    """
    Batches of the raw seeds on the GPU with their images as bytes, decoded when a batch is read: a quarter of the float
    images' size (0.2 instead of 0.8 MB per seed; 5% of nine Long tasks: 1.1 instead of 4.3 GB). The images are k / 255
    exactly, every batch is checked for that.
    """
    def __init__(self, batches, rgb_keys):
        self.rgb_keys, self.packed = list(rgb_keys), []
        for d in batches:
            obs = {k: (v * 255).round().to(torch.uint8) if k in self.rgb_keys else v for k, v in d["obs"].items()}
            self.packed.append({**d, "obs": obs})
            decoded = self.unpack(self.packed[-1])["obs"]
            assert all(torch.equal(decoded[k], d["obs"][k]) for k in self.rgb_keys), "[error] seed images are not k / 255"

    def unpack(self, d):
        # a tensor on the images' device as divisor: by a Python number CUDA multiplies with 1 / 255, off in the last bit
        return {**d, "obs": {k: v.float() / torch.tensor(255.0, device=v.device) if k in self.rgb_keys else v
                             for k, v in d["obs"].items()}}

    def __len__(self):
        return len(self.packed)

    def __getitem__(self, i):
        return self.unpack(self.packed[i])


class SeedDriftER(ER):
    """
    Latent replay with seeded drift compensation (no pretraining, the obs encoder keeps training).

    At the end of task j: all of its training samples are encoded with the current encoder F_j (eval
    mode, center crop) and stored as latents (global condition) + action chunks. seed_fraction of them
    (k-means medoids on the image part of the latent) are kept raw as seeds; every other sample is
    assigned to its nearest seed s(x).

    While training task t, every batch = current-task batch + replay_ratio * batch_size raw seeds of all
    past tasks (through the encoder, with gradient, i.e. a fixed k-means raw buffer as RandER 1%) +
    latent_replay_ratio * batch_size stored latents of past non-seed samples (into the U-Net only).
    Every refit_every steps the seeds are re-encoded with the current encoder F_t (eval mode) and the
    replayed latents are rebuilt (only the image part; low-dim obs and task embedding do not drift):
      none             F_j(x)                                         (stale latents, control)
      seed_offset      F_t(s) + F_j(x) - F_j(s)
      seed_offset_map  F_t(s) + (F_j(x) - F_j(s)) W_j                 (default)
      seed_offset_grad F_t(s) + F_j(x) - F_j(s), with F_t(s) taken from the raw seed replay of the same
                       step (train mode, with encoder gradient): for every replayed seed one random member
                       x of its cluster is added as offset latent with action a(x), instead of the
                       separate latent batch (no extra encoder pass; refit_every unused)
      seed_only_grad   as seed_offset_grad with offset 0: F_t(s) paired with a(x) (no-perturbation control)
      noise_grad       as seed_offset_grad with a random-direction offset of the stored offset's norm
                       (unstructured-perturbation control)
      gen_grad         as seed_offset_grad with the offset sampled from the task's generator
                       (lifelong.generator cond | joint, algos/offset_generator.py); joint also generates the
                       action chunk and proprio of the replayed sample
    lifelong.seed_selection: kmeans (medoids of the image latents) | temporal (seeds spread over the demos in
    proportion to their length, each the middle frame of an equal contiguous segment of its demo, members =
    that segment; dt = (t - t_seed) / 50 is a generator input)
    W_j: ridge map (pulled to the identity) from the centered F_j(seeds of task j) to the centered
    F_t(seeds of task j), fit directly from j to the current encoder (never chained).
    Stored latents are saved to <run>/seed_drift/task<j>.pt and reloaded when a run is resumed (the
    encoder at resume time is no longer F_j).
    lifelong.latent_pred_weight > 0: auxiliary latent prediction on every task (task 0 included). Every current-task
    sample s gets a partner x of its demo 1..latent_pred_max_dt steps later; LatentHead predicts F(x) - F(s) from F(s),
    proprio of s and x, the action chunk of s up to x and dt (no task embedding), target F(x) without gradient, both
    encoded without augmentation; the loss reaches the encoder through F(s). Tests whether an encoder trained to make
    its latents predictable from the motion lets an offset predictor transfer to old tasks
    (experiments/04_flow_generator_softmax_encoder/2026-11-23_latent_predictor). The head is not used for replay.
    lifelong.latent_pred_head=flow: the head is a conditional flow (FlowOffsetHead) of the offset given F(s), proprio of s
    and x, the full action path between them and the signed steps (latent_pred_signed: partners before and after s).
    Extra flow targets on old tasks: latent_pred_seed_pairs (neighbouring raw seeds of a demo, both encoded now) and
    latent_pred_self_replay (offsets sampled from the head at the start of the task). Temporal seeds only.
      raw_grad         plain ER on the raw seeds only (no latent replay): an ER baseline on exactly the same buffer
      oracle_grad      instead of a member per seed, random members' true current latents F_t(x) from their raw frames
                       (no encoder gradient) with their actions: a perfect generator (diagnostic upper bound)
      pred_grad        as seed_offset_grad with the offset sampled from the flow head in the current encoder's space,
                       F_t(s) + G(F_t(s), proprio, actions s -> x, dt): nothing stored per sample but proprio and the
                       action sequence
    """

    def __init__(self, n_tasks, cfg, **policy_kwargs):
        super().__init__(n_tasks=n_tasks, cfg=cfg, **policy_kwargs)
        self.store = []  # per past task: dict(cond, actions, seeds, assign, dt)
        self.generators = []  # per past task: OffsetGenerator (lifelong.generator != none)
        self.shared_gen = None  # SharedOffsetGenerator of all past tasks (lifelong.gen_shared)
        self.seed_loader = None
        self.n_steps = 0
        self.replay_cost = {}
        self.latent_head = None
        self.bridge, self.bridge_k = None, 0  # lifelong.bridge: BridgeHead, basis directions it was fit on
        self.shape_head = None  # lifelong.latent_shape_weight
        self.idm_head = None  # lifelong.latent_shape_idm_weight
        # lifelong.latent_pred_code_dim: per finished task its demos' codes and every frame's demo; the current task's
        # codes (trainable) and frames' demos
        self.code_tables, self.task_demo = [], []
        self.cur_codes = self.cur_demo = None
        self.aux_sum, self.aux_n, self.shape_sum = 0.0, 0, 0.0
        self.aux_var = self.shape_var = None
        self.target_encoder = None
        self.latent_std = None
        self.sr_cond = self.sr_y = None
        self.patch = self.patch_var = None  # drift_compensation=patch_grad (patch_replay.py)
        self.patch_dim_var = self.patch_residuals = self.patch_seed_latents = None

    # ------------------------------------------------------------------ storage at the end of a task
    @torch.no_grad()
    def _encode(self, dataset):
        loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=self.cfg.train.num_workers)
        conds, acts = [], []
        was_training = self.policy.training
        self.policy.eval()
        for data in loader:
            c, a = self.policy.encode_latents(self.map_tensor_to_device(data))
            conds.append(c.float())
            acts.append(a.float())
        self.policy.train(was_training)
        return torch.cat(conds), torch.cat(acts)

    def _partner_layout(self, X, demo, ts, k, task_id):
        """
        seed_selection=<base>_partners (base kmeans | random | temporal): the base layout with k - seed_partner_share * k
        anchors, plus partners seed_partner_delta frames from randomly chosen anchors in the same demo up to k seeds.
        """
        lc = self.cfg.lifelong
        g = torch.Generator().manual_seed(self.cfg.seed * 1000 + task_id)
        n_anchor = k - round(k * lc.get("seed_partner_share", 1 / 3))
        base = lc.seed_selection[: -len("_partners")]
        if base == "kmeans":
            anchors = kmeans_medoids(X, n_anchor, g, n_init=lc.kmeans_n_init)
        elif base == "random":
            anchors = torch.randperm(X.shape[0], generator=g)[:n_anchor]
        elif base == "temporal":
            anchors = temporal_seeds(demo, ts, n_anchor)[0]
        else:
            raise ValueError(f"[error] unknown seed_selection {lc.seed_selection}")
        return with_partners(anchors.cpu().unique(), demo, k, lc.get("seed_partner_delta", 32), g)

    def _image_dim(self):
        if not hasattr(self, "R"):
            dims = self.policy.latent_dims()
            rgb = list(self.cfg.data.obs.modality.rgb)
            assert list(dims)[: len(rgb)] == rgb, dims
            self.R = sum(dims[k] for k in rgb)
        return self.R

    def learn_one_task(self, dataset, task_id, benchmark, result_summary):
        if self.cfg.lifelong.get("world_continuous"):
            assert self.cfg.lifelong.drift_compensation == "world_grad"
            self.world_current_steps = step_actions(dataset).to(self.cfg.device)
            dataset = WithPartner(dataset, 64, signed=True)
        if self.cfg.lifelong.drift_compensation == "patch_grad":
            dataset = patch_replay.with_partners(self, dataset)
        if self._ar_len() > 0:
            # proprio of every frame and the action of every step, for the intermediate frames of the chains
            R, P = self._image_dim(), self._prop_dim()
            self.cur_prop = self._encode(dataset)[0][:, R:R + P]
            self.cur_steps = step_actions(dataset).to(self.cfg.device)
            if self._code_dim() > 0:
                # a learned code per demo (auto-decoder as DeepSDF / GLO), stored at the end of the task: the offline
                # study experiments/04_flow_generator_softmax_encoder/2026-11-27_generator_context_study (width 1024, 100k steps: 0.37 -> 0.27 rel. error)
                assert int(self.cfg.get("pretrain_n_tasks", 0) or 0) == 0, "[error] latent_pred_code_dim without pretraining"
                demo, _ = demo_and_time(dataset)
                self.cur_demo = demo.to(self.cfg.device)
                self.cur_codes = nn.Parameter(torch.zeros(int(demo.max()) + 1, self._code_dim(), device=self.cfg.device))
        # lifelong.latent_pred_current_end_only: no current-task pairs during the task (the head learns the finished task
        # in its end-of-task training on the stored latents), so the replay of old tasks during task t comes from a head
        # that is not pulled toward task t's scenes; seed pairs and self-replay of the old tasks stay
        if self.cfg.lifelong.get("latent_pred_weight", 0.0) > 0 and not self.cfg.lifelong.get(
                "latent_pred_current_end_only", False):
            dataset = WithPartner(dataset, self.cfg.lifelong.latent_pred_max_dt,
                                  self.cfg.lifelong.get("latent_pred_signed", False), self._path_len() if self._flow() else 0,
                                  self._shape_dt())
        return super().learn_one_task(dataset, task_id, benchmark, result_summary)

    def end_task(self, dataset, task_id, benchmark, env=None):
        if isinstance(dataset, WithPartner):
            dataset = dataset.dataset
        head_saved = os.path.exists(os.path.join(self.experiment_dir, "seed_drift", f"latent_head_task{task_id}.pt"))
        super().end_task(dataset, task_id, benchmark)  # self.datasets.append
        path = os.path.join(self.experiment_dir, "seed_drift", f"task{task_id}.pt")
        R = self._image_dim()
        if os.path.exists(path):
            entry = torch.load(path, map_location=self.cfg.device)
            print(f"[info] SeedDriftER: stored latents of task {task_id} loaded from {path}")
        else:
            t0 = time.time()
            cond, acts = self._encode(dataset)
            X = cond[:, :R]
            k = max(2, math.ceil(self.cfg.lifelong.seed_fraction * X.shape[0]))
            demo, ts = demo_and_time(dataset)
            seed_run = self.cfg.lifelong.get("seed_from_run", None)
            if seed_run:
                # the seed frames of another run (same benchmark, order, demos): same-buffer comparisons with
                # k-means seeds, which depend on the run's own encoder; members assigned to the nearest seed here
                seeds = torch.load(os.path.join(seed_run, "seed_drift", f"task{task_id}.pt"), map_location=X.device)["seeds"]
                assign = torch.cdist(X, X[seeds]).argmin(1)
            elif self.cfg.lifelong.get("seed_selection", "kmeans") == "temporal":
                seeds, assign = temporal_seeds(demo, ts, k, self.cfg.lifelong.get("seed_stagger", False))
                seeds, assign = seeds.to(X.device), assign.to(X.device)
            elif self.cfg.lifelong.seed_selection == "trajectory":
                seeds, assign = trajectory_seeds(demo, ts, k, self.cfg.lifelong.get("seed_spacing", 32))
                seeds, assign = seeds.to(X.device), assign.to(X.device)
            elif self.cfg.lifelong.seed_selection == "paired":
                seeds, assign = paired_seeds(demo, ts, k, self.cfg.lifelong.get("seed_per_demo", 2))
                if self.cfg.lifelong.get("seed_fill", False):
                    seeds, assign = fill_seeds(demo, seeds, k - len(seeds))
                print(f"[info] SeedDriftER: paired seeds: {len(seeds)} seeds in {int((torch.bincount(demo[seeds]) > 0).sum())} "
                      f"of {int(demo.max()) + 1} demos, {int((assign >= 0).float().mean() * 100)}% of the samples covered")
                seeds, assign = seeds.to(X.device), assign.to(X.device)
            elif self.cfg.lifelong.seed_selection == "grid":
                spacing = self.cfg.lifelong.get("seed_spacing", 32)
                seeds, assign = grid_seeds(demo, ts, k, spacing)
                print(f"[info] SeedDriftER: grid seeds every {spacing or 'whole demo'} frames + each demo's last frame: "
                      f"{len(seeds)} seeds in {int((torch.bincount(demo[seeds]) > 0).sum())} of {int(demo.max()) + 1} "
                      f"demos, {int((assign >= 0).float().mean() * 100)}% of the samples covered")
                seeds, assign = seeds.to(X.device), assign.to(X.device)
            elif self.cfg.lifelong.seed_selection == "staggered_pairs":
                seeds, assign = staggered_pair_seeds(demo, ts, k)
                if self.cfg.lifelong.get("seed_fill", False):  # at most two per demo so far, the rest of the budget
                    seeds, assign = fill_seeds(demo, seeds, k - len(seeds))
                n_pairs = int((torch.bincount(demo[seeds]) > 1).sum())
                print(f"[info] SeedDriftER: staggered_pairs seeds: {len(seeds)} seeds in {int(demo.max()) + 1} demos, "
                      f"{n_pairs} demos with a second seed")
                seeds, assign = seeds.to(X.device), assign.to(X.device)
            elif self.cfg.lifelong.seed_selection == "random":
                g = torch.Generator().manual_seed(self.cfg.seed * 1000 + task_id)
                seeds = torch.randperm(X.shape[0], generator=g)[:k].sort().values.to(X.device)
                assign = torch.cdist(X, X[seeds]).argmin(1)
            elif self.cfg.lifelong.seed_selection == "facility":
                seeds = facility_seeds(X, demo, k, self.cfg.lifelong.get("seed_facility_cross", 10.0),
                                       self.cfg.lifelong.get("seed_facility_time", 0.2)).to(X.device)
                assign = torch.cdist(X, X[seeds]).argmin(1)
                print(f"[info] SeedDriftER: facility seeds: {len(seeds)} seeds in "
                      f"{int(demo[seeds.cpu()].unique().numel())} of {int(demo.max()) + 1} demos")
            elif self.cfg.lifelong.seed_selection.endswith("_partners"):
                seeds = self._partner_layout(X, demo, ts, k, task_id).to(X.device)
                assign = torch.cdist(X, X[seeds]).argmin(1)
                n_pairs = int((torch.bincount(demo[seeds.cpu()]) > 1).sum())
                print(f"[info] SeedDriftER: {self.cfg.lifelong.seed_selection} seeds: {len(seeds)} seeds in "
                      f"{int(demo[seeds.cpu()].unique().numel())} of {int(demo.max()) + 1} demos, {n_pairs} demos with "
                      f"several seeds")
            else:
                g = torch.Generator().manual_seed(self.cfg.seed * 1000 + task_id)
                seeds = kmeans_medoids(X, k, g, n_init=self.cfg.lifelong.kmeans_n_init).to(X.device)
                assign = torch.cdist(X, X[seeds]).argmin(1)  # index into seeds
            rule = self.cfg.lifelong.get("seed_assign", None)
            if rule == "latent":
                assign = torch.cdist(X, X[seeds]).argmin(1)
            elif rule == "demo":
                assign = demo_assign(demo, seeds.cpu()).to(X.device)
                print(f"[info] SeedDriftER: members of their demo's nearest seed, "
                      f"{int((assign >= 0).float().mean() * 100)}% of the samples covered")
            elif rule == "hybrid":
                assign = hybrid_assign(X, demo, seeds, self.cfg.lifelong.get("seed_assign_reach", None))
                same = demo.to(X.device)[seeds[assign]] == demo.to(X.device)
                print(f"[info] SeedDriftER: {int(same.float().mean() * 100)}% of the samples with a seed of their own "
                      f"demo (AR replay), the rest with the nearest seed in latent space")
            near = None
            reach = self.cfg.lifelong.get("near_seed_reach", None)
            if reach is not None:
                # frames close to a raw seed in latent space replay that seed's fresh latent (+ noise), whatever their
                # demo (experiments/05_ar_latent_dynamics/2026-12-13_spatial_ar_forgetting: there the AR chain is far worse than the seed)
                d, nearest = torch.cdist(X, X[seeds]).min(1)
                not_seed = torch.ones(len(X), dtype=torch.bool, device=X.device)
                not_seed[seeds] = False
                near = not_seed & (d < reach * d[not_seed].median())
                newly = near & (assign < 0)
                assign = torch.where(near, nearest, assign)
                print(f"[info] SeedDriftER: near-seed replay: {int(near.sum())} samples within {reach} x the median seed "
                      f"distance ({int(newly.sum())} of them newly covered), the seed's latent + "
                      f"{self.cfg.lifelong.get('near_seed_offsets', 'noise')}")
            ts = ts.to(X.device)
            dt = (ts - ts[seeds][assign]).float() / 50.0
            entry = {"cond": cond, "actions": acts, "seeds": seeds, "assign": assign, "dt": dt}
            if near is not None:
                entry["near"] = near
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(entry, path)
            print(f"[info] SeedDriftER: task {task_id}: {X.shape[0]} samples stored as latents, "
                  f"{len(seeds)} {self.cfg.lifelong.get('seed_selection', 'kmeans')} seeds raw ({len(seeds) / X.shape[0]:.2%}), {time.time() - t0:.0f} s")
        frac = self.cfg.lifelong.get("latent_fraction", 1.0)
        if frac < 1:
            g = torch.Generator().manual_seed(self.cfg.seed * 1000 + task_id)
            entry["keep"] = (torch.rand(len(entry["cond"]), generator=g) < frac).to(entry["assign"].device)
        self.store.append(entry)
        if self.cfg.lifelong.drift_compensation == "world_grad":
            world_replay.finish(self, task_id, dataset, demo_and_time)
        if self.cfg.lifelong.drift_compensation == "patch_grad":
            patch_replay.finish(self, task_id, dataset)
        if self._code_dim() > 0:
            demo, _ = demo_and_time(dataset)
            self.task_demo.append(demo.to(self.cfg.device))
            # trained during the task; a resumed run reloads the saved codes (_save_or_load_latent_head)
            self.code_tables.append(self.cur_codes if self.cur_codes is not None else
                                    torch.zeros(int(demo.max()) + 1, self._code_dim(), device=self.cfg.device))
        if self.cfg.lifelong.get("latent_pred_weight", 0.0) > 0:
            if self.cfg.lifelong.get("latent_pred_basis_new", 0) > 0 and not head_saved:
                self._grow_basis(task_id, dataset)
            end_steps = self.cfg.lifelong.get("latent_pred_end_steps", 0)
            if end_steps > 0 and not head_saved and task_id >= self.cfg.get("pretrain_n_tasks", 0):
                self._fit_latent_head([task_id], end_steps, "end-of-task training")
            self._save_or_load_latent_head(task_id)
            if self._bridge_on():
                self._fit_bridge(task_id, dataset)
                self._bridge_report(task_id)
        if self.cfg.lifelong.get("generator", "none") != "none":
            if self.cfg.lifelong.get("gen_shared", False):
                self._fit_shared_generator(task_id)
            else:
                self.generators.append(self._fit_generator(entry, task_id))

    def _gen_inputs(self, z_seed, prop, act_flat, dt, temb=None):
        """Generator condition: seed latent F_j(s), (proprio, action if conditional), dt, (task embedding if shared)."""
        parts = [z_seed]
        if self.cfg.lifelong.generator == "cond":
            parts += [prop, act_flat]
        parts.append(dt[:, None])
        if temb is not None:
            parts.append(temb)
        return torch.cat(parts, 1)

    def _shared_gen_data(self, e, seed_lat=None):
        """
        Offsets and shared-generator conditions of an entry's non-seed samples; seed_lat (per seed) replaces the
        stored seed latents in the condition (lifelong.gen_input=current).
        """
        R, P = self._image_dim(), self._prop_dim()
        ns = self._nonseed(e)
        img = e["cond"][:, :R]
        zs = img[e["seeds"]][e["assign"]]
        zc = zs if seed_lat is None else seed_lat[e["assign"]]
        act = e["actions"].reshape(len(e["actions"]), -1)
        C = self._gen_inputs(zc, e["cond"][:, R:R + P], act, e["dt"], e["cond"][:, R + P:])
        return (img - zs)[ns], C[ns]

    def _gen_input_current(self):
        return self.cfg.lifelong.get("gen_input", "old") == "current"

    def _current_seed_latents(self, j):
        """Image latents of task j's raw seeds through the current encoder (eval mode, as the stored latents)."""
        return self._encode(Subset(self.datasets[j], self.store[j]["seeds"].cpu().tolist()))[0][:, : self._image_dim()]

    def _fit_shared_generator(self, task_id):
        """Stage task_id of the continual shared generator (one network, per-task PCA bases, self-replay)."""
        lc = self.cfg.lifelong
        R = self._image_dim()
        path = os.path.join(self.experiment_dir, "seed_drift", f"gen_shared_task{task_id}.pt")
        d, C = self._shared_gen_data(self.store[task_id])
        dev = d.device
        if self.shared_gen is None:
            self.shared_gen = SharedOffsetGenerator(R, C.shape[1] - R, lc.gen_pca, lc.gen_width).to(dev)
        if os.path.exists(path):
            self.shared_gen.ensure_bases(task_id + 1, dev)
            self.shared_gen.load_state_dict(torch.load(path, map_location=dev))
            self.shared_gen.eval()
            print(f"[info] SeedDriftER: shared generator after task {task_id} loaded from {path}")
        else:
            t0 = time.time()
            # gen_input=current: self-replay conditions of earlier tasks with their seeds through the encoder of now
            old_C = torch.cat([self._shared_gen_data(e, self._current_seed_latents(j) if self._gen_input_current()
                                                     else None)[1]
                               for j, e in enumerate(self.store[:task_id])]) if task_id > 0 else None
            for q in self.shared_gen.parameters():  # frozen after the previous stage
                q.requires_grad_(True)
            loss = self.shared_gen.fit_task(d, C, old_C, lc.gen_train_steps, lc.get("gen_new_task_share", 0.5),
                                            lc.gen_sample_steps, seed=self.cfg.seed * 1000 + task_id)
            torch.save(self.shared_gen.state_dict(), path)
            print(f"[info] SeedDriftER: shared generator stage {task_id} ({len(d)} real + "
                  f"{0 if old_C is None else len(old_C)} self-replayed samples): "
                  f"{self.shared_gen.storage_bytes() / 1e6:.1f} MB fp16, final loss {loss:.3f}, {time.time() - t0:.0f} s")
        for q in self.shared_gen.parameters():
            q.requires_grad_(False)

    def _fit_path_dynamics(self, e, task_id):
        """lifelong.generator=path: this task's frozen latent dynamics model (path_dynamics.py)"""
        lc = self.cfg.lifelong
        path = os.path.join(self.experiment_dir, "seed_drift", f"gen_task{task_id}.pt")
        members = torch.nonzero(self._nonseed(e)).squeeze(1)
        dev = e["cond"].device
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(self.cfg.seed * 1000 + task_id)
            gen = PathDynamics(self._image_dim(), self._prop_dim(), e["actions"].shape[-1], PathDynamics.longest(e, members),
                               lc.gen_pca, lc.gen_width, lc.get("gen_layers", 4)).to(dev)
        if os.path.exists(path):
            gen.load_state_dict(torch.load(path, map_location=dev))
            print(f"[info] SeedDriftER: path dynamics of task {task_id} loaded from {path}")
        else:
            t0 = time.time()
            err = gen.fit(e, members, lc.gen_train_steps, seed=self.cfg.seed * 1000 + task_id)
            torch.save(gen.state_dict(), path)
            print(f"[info] SeedDriftER: path dynamics of task {task_id}: {gen.storage_bytes() / 1e6:.2f} MB fp16, error on its "
                  f"{len(members)} members {err:.3f} of their spread, {time.time() - t0:.0f} s")
        for q in gen.parameters():
            q.requires_grad_(False)
        return gen.eval()

    def _fit_generator(self, e, task_id):
        if self.cfg.lifelong.generator == "path":
            return self._fit_path_dynamics(e, task_id)
        R, P = self._image_dim(), self._prop_dim()
        lc = self.cfg.lifelong
        path = os.path.join(self.experiment_dir, "seed_drift", f"gen_task{task_id}.pt")
        nonseed = self._nonseed(e)
        img = e["cond"][:, :R]
        zs = img[e["seeds"]][e["assign"]]
        prop, act = e["cond"][:, R:R + P], e["actions"].reshape(len(e["actions"]), -1)
        C = self._gen_inputs(zs, prop, act, e["dt"])[nonseed]
        gen = OffsetGenerator(R, C.shape[1] - R, lc.gen_pca, act.shape[1], P, lc.generator == "joint",
                              lc.gen_width).to(img.device)
        if os.path.exists(path):
            gen.load_state_dict(torch.load(path, map_location=img.device))
            gen.eval()
            print(f"[info] SeedDriftER: generator of task {task_id} loaded from {path}")
        else:
            t0 = time.time()
            loss = gen.fit((img - zs)[nonseed], act[nonseed], prop[nonseed], C, lc.gen_train_steps,
                           seed=self.cfg.seed * 1000 + task_id)
            torch.save(gen.state_dict(), path)
            print(f"[info] SeedDriftER: generator ({lc.generator}) of task {task_id}: "
                  f"{gen.storage_bytes() / 1e6:.1f} MB fp16, final loss {loss:.3f}, {time.time() - t0:.0f} s")
        for q in gen.parameters():
            q.requires_grad_(False)
        return gen

    def _prop_dim(self):
        dims = self.policy.latent_dims()
        return sum(d for k, d in dims.items() if k not in self.cfg.data.obs.modality.rgb and k != "task_emb")

    # ------------------------------------------------------------------ replay setup
    def start_task(self, task):
        Sequential.start_task(self, task)  # not ER.start_task (truncated per-task buffers)
        if self.cfg.lifelong.get("latent_pred_weight", 0.0) > 0:
            self.optimizer.add_param_group({"params": self._get_latent_head().parameters()})
            if self.cur_codes is not None:
                self.optimizer.add_param_group({"params": [self.cur_codes], "lr": 10 * self.cfg.train.optimizer.kwargs.lr})
        if self._shape_dt() > 0:
            self.optimizer.add_param_group({"params": self._get_shape_head().parameters()})
            if self.cfg.lifelong.get("latent_shape_idm_weight", 0.0) > 0:
                self.optimizer.add_param_group({"params": self._get_idm_head().parameters()})
        self.seed_loader = None
        if self.cfg.lifelong.drift_compensation == "patch_grad":
            patch_replay.begin(self)
        if self.current_task <= 0:
            if self.cfg.lifelong.get("world_continuous"):
                world_replay.begin(self)
            return
        assert len(self.store) == len(self.datasets) == task, "[error] SeedDriftER store out of sync"
        dev = self.cfg.device
        bs = self.cfg.train.batch_size
        # raw seeds of all past tasks: replay loader (encoder gradient) and a cached copy for refits
        seed_sets = [Subset(ds, e["seeds"].cpu().tolist()) for ds, e in zip(self.datasets, self.store)]
        seed_all = torch.utils.data.ConcatDataset(seed_sets)
        lc = self.cfg.lifelong
        if self._one_image():
            assert (lc.drift_compensation == "patch_grad" and not lc.patch_end_steps and lc.patch_self_replay != "start"
                    and not lc.patch_current_generated and not lc.patch_replay_seed_diff), \
                "[error] seed_one_image: only the patch generator without end-of-task fit, moving self-replay"
            seed_all = OneImage(seed_all, self.policy.rgb_keys, self.policy.n_obs_steps)
        uses_paths = self._flow() and (lc.drift_compensation == "pred_grad" or lc.get("latent_pred_self_replay", False)
                                        or lc.get("latent_pred_seed_pairs", False))
        if uses_paths:
            assert (lc.get("seed_selection", "kmeans") in ("temporal", "trajectory", "staggered_pairs", "paired")
                    or lc.get("seed_assign", None) in ("demo", "hybrid")), \
                "[error] action paths need members of a seed of their demo (temporal, trajectory, staggered_pairs, " \
                "paired seeds or seed_assign=demo)"
            assert lc.get("seed_assign", None) != "hybrid" or self._ar_len() > 0, \
                "[error] seed_assign=hybrid replays own-demo members with the AR chain only (latent_pred_ar_len > 0)"
        assert lc.get("cross_demo_offsets", "noise") != "gen" or (lc.get("generator", "none") == "cond"
                                                                  and lc.get("gen_shared", False)), \
            "[error] cross_demo_offsets=gen samples from the shared generator (generator=cond, gen_shared=true)"
        assert not self._offset_map_on() or lc.drift_compensation in ("gen_grad", "seed_offset_grad"), \
            "[error] offset_map=seeds maps old-space offsets (drift_compensation gen_grad or seed_offset_grad)"
        assert lc.get("generator", "none") != "path" or (lc.drift_compensation == "seed_offset_grad" and not lc.get("gen_shared", False)
                                                         and lc.get("seed_selection", "kmeans") == "paired"), \
            "[error] generator=path: drift_compensation=seed_offset_grad, gen_shared=false, paired seeds"
        assert not self._bridge_on() or (lc.get("seed_selection", "kmeans") == "paired" and lc.drift_compensation == "pred_grad"
                                         and lc.get("latent_pred_seed_pairs", False) and self._ar_len() > 0
                                         and lc.get("latent_pred_basis_new", 0) > 0), \
            "[error] bridge needs paired seeds (consecutive in the seed list), pred_grad with seed pairs, the AR chain " \
            "(latent_pred_ar_len > 0) and the basis head (latent_pred_basis_new > 0)"
        seed_ds = Indexed(seed_all)
        if lc.drift_compensation == "world_grad":
            world_replay.setup(self)
        if self._ar_len() > 0:
            self._setup_ar_tables()
            if lc.get("latent_pred_pretrain_steps", 0) > 0 and task == self.cfg.get("pretrain_n_tasks", 0):
                self._pretrain_latent_head()
        if lc.drift_compensation == "patch_grad":
            seed_ds = WithSeedPartner(seed_all, self._seed_partners())
        if self._flow() and lc.get("latent_pred_seed_pairs", False):
            if self._ar_len() > 0:
                seed_ds = WithSeedPartner(seed_all, self._seed_partners())
            else:
                seed_ds = WithNeighbor(seed_all, torch.utils.data.ConcatDataset(self._seed_neighbors()))
        if lc.drift_compensation == "lerp_grad":
            assert lc.get("seed_selection", "kmeans") == "grid", "[error] lerp_grad needs grid seeds (both demo ends seeds)"
            seed_ds = WithNeighborSeeds(seed_all, *self._neighbor_seeds())
        self.seed_loader = iter(DataLoader(
            seed_ds, batch_size=max(1, round(self.cfg.lifelong.replay_ratio * bs)),
            num_workers=self.cfg.train.num_workers, sampler=EndlessRandomSampler(len(seed_all), self.cfg.seed + task)))
        # raw_grad never re-encodes the seeds
        self.seed_batches = [] if lc.drift_compensation == "raw_grad" and not self._offset_map_on() else SeedCache(
            (self.map_tensor_to_device(d) for d in
             DataLoader(seed_all, batch_size=128, shuffle=False, num_workers=self.cfg.train.num_workers)), self.policy.rgb_keys)
        if lc.drift_compensation == "oracle_grad":
            # the raw frames of all replayed members (covered non-seed samples), a diagnostic upper bound
            mem_all = torch.utils.data.ConcatDataset(
                [Subset(ds, torch.nonzero(self._nonseed(e)).squeeze(1).cpu().tolist())
                 for ds, e in zip(self.datasets, self.store)])
            if lc.get("oracle_member_grad", "none") == "near":
                mem_all = Indexed(mem_all)
            self.mem_loader = iter(DataLoader(
                mem_all, batch_size=max(1, round(self.cfg.lifelong.replay_ratio * bs)),
                num_workers=self.cfg.train.num_workers, sampler=EndlessRandomSampler(len(mem_all), self.cfg.seed + 1000 + task)))

        # replayed latents: the non-seed samples of all past tasks
        R = self._image_dim()
        off, low, acts, task_of, seed_of, sample_of = [], [], [], [], [], []
        seed_base = 0
        self.seed_task, self.seed_stale = [], []
        for j, e in enumerate(self.store):
            nonseed = self._nonseed(e).to(dev)
            img = e["cond"][:, :R]
            s_img = img[e["seeds"]]
            if lc.drift_compensation in ("world_grad", "patch_grad"):
                off.append(img.new_empty((int(nonseed.sum()), 0)))
            elif lc.get("generator", "none") == "path":  # the members' true latents are not used any more
                off.append(self.generators[j].offsets(e, torch.nonzero(nonseed).squeeze(1)))
            else:
                off.append((img - s_img[e["assign"]])[nonseed])
            low.append(e["cond"][nonseed, R:])
            acts.append(e["actions"][nonseed])
            task_of.append(torch.full((int(nonseed.sum()),), j, device=dev))
            seed_of.append(e["assign"][nonseed] + seed_base)
            sample_of.append(torch.nonzero(nonseed).squeeze(1))
            self.seed_task.append(torch.full((len(e["seeds"]),), j, device=dev))
            self.seed_stale.append(s_img)
            seed_base += len(e["seeds"])
        self.lat_off, self.lat_low = torch.cat(off), torch.cat(low)
        self.lat_actions, self.lat_task, self.lat_seed = torch.cat(acts), torch.cat(task_of), torch.cat(seed_of)
        self.lat_dt = torch.cat([e["dt"][self._nonseed(e)] for e in self.store])
        self.lat_sample = torch.cat(sample_of)  # index of every replayed latent in its task's dataset
        # lifelong.near_seed_reach: members close to their seed in latent space get the seed's latent (+ noise), no AR
        self.lat_near = torch.cat([e["near"][self._nonseed(e)] if "near" in e else
                                   torch.zeros(int(self._nonseed(e).sum()), dtype=torch.bool, device=dev)
                                   for e in self.store])
        self.lat_same = self._members_of_own_demo() & ~self.lat_near
        if lc.drift_compensation == "lerp_grad":
            self._setup_lerp()
        self.seed_task, self.seed_stale = torch.cat(self.seed_task), torch.cat(self.seed_stale)
        self.seed_step_diff = self._seed_step_diffs(self.seed_stale) if self._one_image() else None
        self.seed_var = self.seed_stale.var(0).mean().clamp(min=1e-8)  # scale of the seed distillation loss
        self.lat_gen = torch.Generator(device=dev).manual_seed(self.cfg.seed + task)
        # non-seed members of every seed's cluster (seed_offset_grad draws one per replayed seed)
        self.member_order = torch.argsort(self.lat_seed)
        self.seed_count = torch.bincount(self.lat_seed, minlength=len(self.seed_stale))
        self.seed_start = torch.cumsum(self.seed_count, 0) - self.seed_count
        self.lat_perm, self.lat_pos = None, 0
        self.lat_bs = max(1, round(self.cfg.lifelong.latent_replay_ratio * bs))
        self.n_steps = 0
        self.sr_cond = self.sr_y = None
        if uses_paths:
            self._setup_flow_paths()
            if lc.get("latent_pred_self_replay", False):
                self._setup_self_replay()
        self._refit()

        n_seed, n_lat = len(self.seed_stale), len(self.lat_off)
        raw_b, lat_b = self._bytes_per_sample()
        self.replay_cost = {
            "replay": f"seed_drift ({self.cfg.lifelong.drift_compensation})",
            "n_seed_raw": n_seed, "n_latent": n_lat,
            "raw_bytes_per_sample": raw_b, "latent_bytes_per_sample": lat_b,
            "buffer_bytes": int(n_seed * raw_b + (n_seed + n_lat) * lat_b),
            "buffer_bytes_if_all_raw": int((n_seed + n_lat) * raw_b),
        }
        if self.generators or self.shared_gen is not None:
            gen_b = self.shared_gen.storage_bytes() if self.shared_gen is not None else sum(g.storage_bytes() for g in self.generators)
            side = 0 if self.cfg.lifelong.generator == "joint" else 2 * (self._prop_dim() + self.lat_actions[0].numel())
            self.replay_cost.update({
                "generator_bytes_fp16": int(gen_b), "side_bytes_per_sample_fp16": int(side),
                "buffer_bytes_generator": int(n_seed * raw_b + n_seed * 2 * R + n_lat * (side + 2) + gen_b)})
            print(f"[info] SeedDriftER generator storage: {gen_b / 1e6:.1f} MB generators + {side} B/sample "
                  f"side info, total {self.replay_cost['buffer_bytes_generator'] / 1e6:.1f} MB")
        self._print_storage_fp16(n_seed, n_lat)
        if lc.drift_compensation == "patch_grad":
            patch_replay.setup(self)
        if lc.drift_compensation == "oracle_grad" and lc.get("oracle_member_grad", "none") == "near":
            patch_replay.setup_near(self)
        if lc.get("world_continuous"):
            world_replay.begin(self)
        n_save = self.cfg.lifelong.get("gen_save_samples", 0)
        if n_save > 0 and (self.generators or self.shared_gen is not None):
            self._save_generated_samples(task, n_save)
        print(f"[info] SeedDriftER: {n_seed} raw seeds + {n_lat} latents of {task} past tasks, "
              f"compensation {self.cfg.lifelong.drift_compensation}, "
              f"{self.replay_cost['buffer_bytes'] / 1e6:.1f} MB (all raw: "
              f"{self.replay_cost['buffer_bytes_if_all_raw'] / 1e6:.1f} MB)")

    def _neighbor_seeds(self):
        """For every seed (index into all past seeds) the previous and the next seed of its demo, itself at the ends."""
        prev, nxt, base = [], [], 0
        for ds, e in zip(self.datasets, self.store):
            d = demo_and_time(ds)[0][e["seeds"].cpu()]
            i = torch.arange(len(d))
            same = d[1:] == d[:-1]
            prev.append(base + torch.where(torch.cat([torch.tensor([False]), same]), i - 1, i))
            nxt.append(base + torch.where(torch.cat([same, torch.tensor([False])]), i + 1, i))
            base += len(d)
        return torch.cat(prev), torch.cat(nxt)

    def _setup_lerp(self):
        """lerp_grad: per replayed latent whether its neighbouring seed is the next one, and its position tau toward it."""
        tau, after = [], []
        for ds, e in zip(self.datasets, self.store):
            x = torch.nonzero(self._nonseed(e)).squeeze(1)
            s, a = e["seeds"], e["assign"][x]
            nxt = x > s[a]
            b = a + 2 * nxt.long() - 1
            demo = demo_and_time(ds)[0].to(x.device)
            assert (demo[s[b]] == demo[x]).all(), "[error] lerp_grad: a member without a seed of its demo on both sides"
            tau.append((x - s[a]).abs().float() / (s[b] - s[a]).abs().float())
            after.append(nxt)
        self.lat_tau, self.lat_after = torch.cat(tau), torch.cat(after)

    @torch.no_grad()
    def _lerp_offsets(self, data, n_cur, prev_obs, next_obs, valid, mem, z_s):
        """
        drift_compensation=lerp_grad: a member between its seed and the neighbouring seed of its demo on its side, both
        through the encoder of now (train mode, as the step's seeds): offset tau (z_n - z_s) from its seed, nothing learned.
        """
        def encode(obs):
            b = self.policy._dp_batch({"obs": self.map_tensor_to_device(obs), "task_emb": data["task_emb"][n_cur:],
                                       "actions": data["actions"][n_cur:]})
            return self.policy.dp.obs_encoder(self.policy.dp.normalizer.normalize(b["obs"]))[valid, :self._image_dim()]

        z_n = torch.where(self.lat_after[mem][:, None], encode(next_obs), encode(prev_obs))
        return self.lat_tau[mem][:, None] * (z_n - z_s)

    def _members_of_own_demo(self):
        """
        Per replayed latent: is its seed in its own demo (an action path exists, AR replay)? Only seed_assign=hybrid
        mixes both; every other layout's members are all of one kind (all True: paths are used only by path layouts).
        """
        dev = self.cfg.device
        if self.cfg.lifelong.get("seed_assign", None) != "hybrid":
            return torch.ones(sum(int(self._nonseed(e).sum()) for e in self.store), dtype=torch.bool, device=dev)
        same = []
        for ds, e in zip(self.datasets, self.store):
            ns = torch.nonzero(self._nonseed(e)).squeeze(1)
            demo = demo_and_time(ds)[0].to(dev)
            same.append(demo[ns] == demo[e["seeds"][e["assign"][ns]]])
        same = torch.cat(same)
        rest = ("offsets from the shared generator" if self.cfg.lifelong.get("cross_demo_offsets", "noise") == "gen"
                else "noise")
        print(f"[info] SeedDriftER hybrid replay: {int(same.sum())} of {len(same)} replayed latents from a seed of their "
              f"own demo (AR), the rest {rest} around the nearest seed in latent space")
        return same

    @staticmethod
    def _nonseed(e):
        """
        Replayed latents: samples that are not seeds and have a seed (trajectory seeds leave demos uncovered), only the
        kept share with lifelong.latent_fraction < 1.
        """
        m = e["assign"] >= 0
        if "keep" in e:
            m = m & e["keep"]
        m[e["seeds"]] = False
        return m

    def _print_storage_fp16(self, n_seed, n_lat):
        """
        Storage of the replayed memory in fp16, seeds counted as latent samples (frozen encoder): latent replay stores
        image latent + proprio + action chunk per sample, pred_grad / noise_grad proprio + action chunk per member (+ the
        offset norm for noise_grad) and pred_grad the flow head (experiments/04_flow_generator_softmax_encoder/2026-11-27_generator_vs_latent_equal_storage).
        """
        R, P = self._image_dim(), self._prop_dim()
        n_act = self.policy.horizon * self.cfg.shape_meta.ac_dim
        lat16, side16 = 2 * (R + P + n_act), 2 * (P + n_act)
        mode = self.cfg.lifelong.drift_compensation
        if mode == "pred_grad":
            head = 2 * sum(p.numel() for p in self._get_latent_head().parameters())
            head += 2 * sum(c.numel() for c in self.code_tables)  # per-demo codes (lifelong.latent_pred_code_dim)
            if self.bridge is not None:
                head += 2 * sum(p.numel() for p in self.bridge.parameters())
            total = n_seed * lat16 + n_lat * side16 + head
        elif mode == "world_grad":
            head = 2 * sum(v.numel() for v in self.world.state_dict().values())  # with lifelong.world_basis_new's basis
            total = n_seed * lat16 + n_lat * side16 + head
            raw, _ = self._bytes_per_sample()
            self.replay_cost["world_raw_seed_fp16_bytes"] = int(n_seed * raw + n_lat * side16 + head)
        elif mode == "patch_grad":
            head = 2 * sum(v.numel() for v in self.patch.state_dict().values())
            total = n_seed * lat16 + n_lat * side16 + head
            raw, _ = self._bytes_per_sample()  # with the raw seeds; 2 bytes per member: its nearest seed
            self.replay_cost["patch_raw_seed_fp16_bytes"] = int(n_seed * raw + n_lat * (side16 + 2) + head)
            print(f"[info] SeedDriftER storage with raw seeds: {n_seed} x {raw / 1e3:.1f} kB + {n_lat} x {side16 + 2} B + "
                  f"generator {head / 1e6:.2f} MB = {self.replay_cost['patch_raw_seed_fp16_bytes'] / 1e6:.1f} MB")
        elif mode == "noise_grad":
            head, total = 0, n_seed * lat16 + n_lat * (side16 + 2)
        elif mode == "lerp_grad":
            head, total = 0, n_seed * lat16 + n_lat * side16
        elif self.cfg.lifelong.get("generator", "none") == "path":
            head = sum(g.storage_bytes() for g in self.generators)
            total = n_seed * lat16 + n_lat * side16 + head
        else:
            head, total = 0, (n_seed + n_lat) * lat16
        self.replay_cost["storage_bytes_fp16"] = int(total)
        print(f"[info] SeedDriftER storage (fp16, seeds as latents, {mode}): {n_seed} seeds + {n_lat} replayed samples, "
              f"head {head / 1e6:.2f} MB, total {total / 1e6:.2f} MB")

    def _one_image(self):
        return bool(self.cfg.lifelong.get("seed_one_image", False))

    def _seed_step_diffs(self, latents):
        """lifelong.seed_one_image, stored per raw seed: its latents of the earlier observation steps minus those of the
        newest one through its task's own encoder (0 for the newest; order as in the latent: camera, step, channels)."""
        z = latents.float().unflatten(1, (len(self.policy.rgb_keys), self.policy.n_obs_steps, -1))
        return (z - z[:, :, -1:]).flatten(1).half()

    def _bytes_per_sample(self):
        meta = self.cfg.shape_meta["all_shapes"]
        n_obs = self.cfg.policy.n_obs_steps
        action_bytes = 4 * self.cfg.policy.horizon * self.cfg.shape_meta["ac_dim"]
        images = sum(int(np.prod(meta[k])) for k in self.cfg.data.obs.modality.rgb)
        raw = action_bytes + n_obs * (images + 4 * sum(int(np.prod(meta[k])) for k in self.cfg.data.obs.modality.low_dim))
        if self._one_image():  # one step's images and the fp16 latent differences of the others
            raw += (n_obs - 1) * (2 * self._image_dim() // n_obs - images)
        dims = self.policy.latent_dims()
        lat = action_bytes + 4 * sum(d for k, d in dims.items() if k != "task_emb")
        return int(raw), int(lat)

    # ------------------------------------------------------------------ drift compensation
    @torch.no_grad()
    def _refit(self):
        mode = self.cfg.lifelong.drift_compensation
        R = self._image_dim()
        if mode == "none":
            self.lat_img = self.seed_stale[self.lat_seed] + self.lat_off
            return
        if mode.endswith("_grad"):
            self.lat_img = None  # built per step in observe
            if self._offset_map_on():
                self._fit_offset_maps()
            return
        was_training = self.policy.training
        self.policy.eval()
        cur = torch.cat([self.policy.encode_latents(d)[0].float()[:, :R] for d in self.seed_batches])
        self.policy.train(was_training)
        base = cur[self.lat_seed]
        if mode == "seed_offset":
            self.lat_img = base + self.lat_off
        elif mode == "seed_offset_map":
            img = torch.empty_like(self.lat_off)
            alpha = self.cfg.lifelong.ridge_alpha
            drift = []
            for j in range(len(self.store)):
                sm = self.seed_task == j
                sj, st = self.seed_stale[sm], cur[sm]
                W = ridge_to_identity(sj - sj.mean(0), st - st.mean(0), alpha)
                lm = self.lat_task == j
                img[lm] = base[lm] + self.lat_off[lm] @ W
                drift.append(((st - sj) ** 2).sum(1).mean().item() / ((st - st.mean(0)) ** 2).sum(1).mean().item())
            self.lat_img = img
            if self.n_steps == 0:
                print("[info] SeedDriftER seed drift (err/var of stale seed latents) per past task: "
                      + " ".join(f"{d:.2f}" for d in drift))
        else:
            raise ValueError(f"[error] unknown lifelong.drift_compensation {mode}")

    def _offset_map_on(self):
        return self.cfg.lifelong.get("offset_map", "none") == "seeds"

    @torch.no_grad()
    def _fit_offset_maps(self):
        """
        lifelong.offset_map=seeds: per past task the map of old-space offsets into the current encoder's space
        (fit_seed_map) from its raw seeds, at the start of the task and every refit_every steps. The offsets stay those of
        the task's own encoder and get up to 2.2x too long and turned as the encoder trains on
        (experiments/2026-12-22_generator_postmortem, drift_map.py). Nothing extra is stored: the seeds' latents F_j(s)
        are the shared generator's condition already.
        """
        R = self._image_dim()
        was_training = self.policy.training
        self.policy.eval()
        cur = torch.cat([self.policy.encode_latents(d)[0].float()[:, :R] for d in self.seed_batches])
        self.policy.train(was_training)
        self.offset_maps = []
        for j in range(len(self.store)):
            sm = self.seed_task == j
            self.offset_maps.append(fit_seed_map(self.seed_stale[sm].float(), cur[sm], self.cfg.lifelong.get("offset_map_ridge", 0.1)))
        if self.n_steps == 0:
            print("[info] SeedDriftER: offset maps from the raw seeds, mean scale per past task: "
                  + " ".join(f"{m[0].mean().item():.2f}" for m in self.offset_maps))

    @torch.no_grad()
    def _map_offsets(self, off, task):
        """Old-space offsets of members of the tasks task (one index per row) in the current encoder's space."""
        out = torch.empty_like(off)
        for j in torch.unique(task).tolist():
            m = task == j
            scale, X, A = self.offset_maps[j]
            out[m] = off[m] * scale + (off[m] @ X.T) @ A
        return out

    def _next_latent_indices(self):
        n, out, need = len(self.lat_off), [], self.lat_bs
        while need > 0:
            if self.lat_perm is None or self.lat_pos >= n:
                self.lat_perm = torch.randperm(n, generator=self.lat_gen, device=self.lat_off.device)
                self.lat_pos = 0
            take = self.lat_perm[self.lat_pos: self.lat_pos + need]
            self.lat_pos += len(take)
            need -= len(take)
            out.append(take)
        return torch.cat(out)

    def _oracle_latents(self):
        """
        drift_compensation=oracle_grad: a batch of random members' true current latents F_t(x) (their raw frames through
        the current encoder in train mode, without gradient, with their own proprio and task embedding) and their action
        chunks: a perfect generator, the upper bound of generated replay on the same buffer (members' raw frames needed).
        lifelong.oracle_member_grad=near: the same latents, but the policy loss on them also trains the encoder, through the
        image of the member's nearest raw seed of its task as if the member were that seed's latent + a fixed offset (the rule
        of patch_member_grad=near, patch_replay.replay_with_grad; the nearest seeds are encoded in addition to the step's).
        """
        data = self.map_tensor_to_device(next(self.mem_loader))
        index = data.pop("seed_index", None)  # position among the replayed members, only with oracle_member_grad=near
        b, encode = self.policy._dp_batch(data), lambda obs: self.policy.dp.obs_encoder(self.policy.dp.normalizer.normalize(obs))
        with torch.no_grad():
            z = encode(b["obs"])
        if index is None:
            return z, b["action"]
        R = self._image_dim()
        seed = encode(self.policy._dp_batch(patch_replay.raw_seeds(self, self.near_seed[index]))["obs"])[:, :R]
        return torch.cat([seed + (z[:, :R] - seed).detach(), z[:, R:]], dim=1), b["action"]

    def _step_offsets(self, mode, mem):
        """Offsets (F_j image space) added to the fresh seed latents for the cluster members mem."""
        if mode in ("seed_offset_grad", "raw_grad"):  # raw_grad: mem is empty
            return self.lat_off[mem]
        if mode == "seed_only_grad":
            return torch.zeros_like(self.lat_off[mem])
        if mode == "noise_grad":
            d = self.lat_off[mem]
            e = torch.randn(d.shape, device=d.device, generator=self.lat_gen)
            return e / e.norm(dim=1, keepdim=True) * d.norm(dim=1, keepdim=True)
        raise ValueError(f"[error] unknown lifelong.drift_compensation {mode}")

    def _seed_distill_loss(self, nobs, n_cur, sidx):
        """
        lifelong.seed_distill_weight: the raw seeds of this step through the encoder again without augmentation (eval
        transforms, as their stored latents; with gradient), pulled toward their latents F_j(s) stored at the end of
        their task, relative to the stored seeds' mean per-dimension variance. Less encoder drift where the old tasks
        live keeps their stored offsets valid (experiments/04_flow_generator_softmax_encoder/2026-11-23_spatial_drift).
        """
        enc = self.policy.dp.obs_encoder
        enc.eval()
        feat = enc({k: v[n_cur:] for k, v in nobs.items()})[:, : self._image_dim()]
        enc.train()
        return ((feat - self.seed_stale[sidx]) ** 2).mean() / self.seed_var

    @torch.no_grad()
    def _save_generated_samples(self, task, n):
        """
        For analysis (lifelong.gen_save_samples): per past task j, n random replayed (non-seed) samples with the
        generated and the true offset (F_j space), and the latent they are replayed as, F_t(s) + d_gen, next to the
        true current latent F_t(x) (image part, encoder at the start of task t, eval mode). Own RNG, so the
        training's random stream is unchanged. -> seed_drift/generated_task<t>.pt
        """
        R = self._image_dim()
        g = torch.Generator(device=self.lat_off.device).manual_seed(self.cfg.seed * 1000 + 777 + task)
        out = {}
        for j, e in enumerate(self.store):
            idx = torch.nonzero(self.lat_task == j).squeeze(1)
            mem = idx[torch.randperm(len(idx), generator=g, device=idx.device)[:n]]
            sample = self.lat_sample[mem]
            seed_sample = e["seeds"][e["assign"][sample]]
            z_x = self._encode(Subset(self.datasets[j], sample.cpu().tolist()))[0][:, :R]
            z_s = self._encode(Subset(self.datasets[j], seed_sample.cpu().tolist()))[0][:, :R]
            d_gen = self._generate(mem, generator=g, seed_lat=z_s if self._gen_input_current() else None)[0]
            out[j] = {"sample": sample.cpu(), "seed_sample": seed_sample.cpu(), "d_gen": d_gen.cpu(),
                      "d_true": self.lat_off[mem].cpu(), "z_seed_t": z_s.cpu(), "z_true_t": z_x.cpu(),
                      "actions": self.lat_actions[mem].cpu()}
        path = os.path.join(self.experiment_dir, "seed_drift", f"generated_task{task}.pt")
        torch.save(out, path)
        print(f"[info] SeedDriftER: {n} generated replay samples per past task saved to {path}")

    @torch.no_grad()
    def _generate(self, mem, generator=None, seed_lat=None):
        """
        Generated offsets, flat actions and proprio (the latter two None for conditional generators); seed_lat (per
        member) replaces the stored seed latents in the condition (lifelong.gen_input=current).
        """
        generator = self.lat_gen if generator is None else generator
        R, P = self._image_dim(), self._prop_dim()
        joint = self.cfg.lifelong.generator == "joint"
        off = torch.empty_like(self.lat_off[mem])
        act = torch.empty(len(mem), self.lat_actions[0].numel(), device=off.device) if joint else None
        prop = torch.empty(len(mem), P, device=off.device) if joint else None
        task = self.lat_task[mem]
        for j in torch.unique(task).tolist():
            m = task == j
            mm = mem[m]
            shared = self.shared_gen is not None
            z_seed = self.seed_stale[self.lat_seed[mm]] if seed_lat is None else seed_lat[m]
            C = self._gen_inputs(z_seed, self.lat_low[mm][:, :P],
                                 self.lat_actions[mm].reshape(len(mm), -1), self.lat_dt[mm],
                                 self.lat_low[mm][:, P:] if shared else None)
            if shared:
                d, a, p = self.shared_gen.sample(C, j, self.cfg.lifelong.gen_sample_steps, generator), None, None
            else:
                d, a, p = self.generators[j].sample(C, self.cfg.lifelong.gen_sample_steps, generator)
            off[m] = d
            if joint:
                act[m], prop[m] = a, p
        return off, act, prop

    # ------------------------------------------------------------------ auxiliary latent prediction
    def _flow(self):
        return self.cfg.lifelong.get("latent_pred_head", "regression") == "flow"

    def _path_len(self):
        return self.cfg.lifelong.get("latent_pred_path_len", 48)

    def _ar_len(self):
        L = self.cfg.lifelong.get("latent_pred_ar_len", 0)
        assert L == 0 or (self._flow() and L == self._path_len()), "[error] latent_pred_ar_len needs the flow head, path_len = ar_len"
        return L

    def _setup_ar_tables(self):
        """Proprio and step actions of all frames of all past tasks in one index space, every seed's frame in it."""
        R, P, dev = self._image_dim(), self._prop_dim(), self.cfg.device
        sizes = torch.tensor([len(e["cond"]) for e in self.store], device=dev)
        self.old_base = torch.cumsum(sizes, 0) - sizes
        self.old_prop = torch.cat([e["cond"][:, R:R + P] for e in self.store])
        self.old_steps = torch.cat([e["actions"][:, 0] for e in self.store]).to(dev)
        self.seed_g = torch.cat([b + e["seeds"].to(dev) for b, e in zip(self.old_base, self.store)])
        self.old_code = self._old_code_table()

    def _old_code_table(self):
        """
        lifelong.latent_pred_code_dim: the per-demo code of every old frame, None without codes. Gathered anew where the
        last task's codes are still trained (its end-of-task training): a table built once keeps one autograd graph.
        """
        if self._code_dim() == 0:
            return None
        return torch.cat([codes[demo] for codes, demo in zip(self.code_tables, self.task_demo)])

    def _code_dim(self):
        return self.cfg.lifelong.get("latent_pred_code_dim", 0)

    def _cur_code_table(self):
        """Per frame of the current task its demo's code (trainable), None without codes."""
        return self.cur_codes[self.cur_demo] if self._code_dim() > 0 else None

    def _pretrain_latent_head(self):
        """
        lifelong.latent_pred_pretrain_steps (pretrain_n_tasks, frozen obs encoder): before the first continual task the
        flow head is fit on all pretrained tasks at once, on their stored latents (exact for a frozen encoder): partners
        up to latent_pred_max_dt steps before / after in the demo, AR-chained and trained on the last step as the
        current-task loss.
        """
        assert self.cfg.policy.get("freeze_obs_encoder", False), "[error] latent_pred_pretrain_steps needs a frozen encoder"
        self._fit_latent_head(list(range(len(self.store))), self.cfg.lifelong.latent_pred_pretrain_steps, "pretraining")

    def _fit_latent_head(self, tasks, steps, label):
        """
        Head-only training of the flow head (batch 256, own Adam) on all frames of the stored tasks `tasks`: partners up
        to latent_pred_max_dt steps before / after in the demo, AR-chained and trained on the last step as the
        current-task loss; with self-replay targets of older tasks (self.sr_cond) half of every step on those
        (lifelong.latent_pred_end_steps; the offline study experiments/04_flow_generator_softmax_encoder/2026-11-27_generator_context_study found the head
        undertrained: 100k instead of 20k steps nearly halved its error).
        """
        self._setup_ar_tables()
        R, dev, L = self._image_dim(), self.cfg.device, self.cfg.lifelong.latent_pred_max_dt
        lat = torch.cat([e["cond"][:, :R] for e in self.store]).float()
        demo, ts = zip(*[demo_and_time(ds) for ds in self.datasets])
        demo = torch.cat([d + 1000 * j for j, d in enumerate(demo)]).to(dev)
        ts = torch.cat(ts).to(dev)
        _, inv, counts = torch.unique(demo, return_inverse=True, return_counts=True)
        lo, hi = -ts.clamp(max=L), (counts[inv] - 1 - ts).clamp(max=L)
        frames = torch.cat([b + torch.arange(len(self.store[j]["cond"]), device=dev)
                            for j, b in enumerate(self.old_base) if j in tasks])
        frames = frames[hi[frames] > lo[frames]]
        head = self._get_latent_head().train()
        lr = self.cfg.train.optimizer.kwargs.lr
        groups = [{"params": head.parameters(), "lr": lr}]
        if self.cur_codes is not None:  # the finished task's codes, part of self.old_code
            groups.append({"params": [self.cur_codes], "lr": 10 * lr})
        opt = torch.optim.Adam(groups)
        g = torch.Generator(device=dev).manual_seed(self.cfg.seed + 1000 * len(self.store))
        total, t0 = 0.0, time.time()
        for step in range(steps):
            i = frames[torch.randint(len(frames), (256,), device=dev, generator=g)]
            r = lo[i] + (torch.rand(len(i), device=dev, generator=g) * (hi[i] - lo[i])).long()
            dt = r + (r >= 0).long()  # lo..-1 and 1..hi
            c, z_in = self._ar_last_step(lat[i], i, i + dt, self.old_prop, self.old_steps, self._old_code_table())
            loss = head.loss(c, lat[i + dt] - z_in)
            if self.sr_cond is not None:
                k = torch.randint(len(self.sr_cond), (256,), device=dev, generator=g)
                loss = 0.5 * (loss + head.loss(self.sr_cond[k].float(), self.sr_y[k]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            if (step + 1) % 2000 == 0:
                print(f"[info] SeedDriftER flow head {label} on tasks {tasks}: step {step + 1} / {steps}, "
                      f"loss {total / 2000:.4f}, {time.time() - t0:.0f} s", flush=True)
                total = 0.0

    def _grow_basis(self, task_id, dataset):
        """lifelong.latent_pred_basis_new: the head's basis grows by the new task's single-step offsets (stored latents)."""
        lat = self.store[task_id]["cond"][:, : self._image_dim()].float()
        demo, ts = demo_and_time(dataset)
        demo, ts = demo.to(lat.device), ts.to(lat.device)
        g = torch.Generator(device=lat.device).manual_seed(self.cfg.seed * 1000 + task_id)
        a = torch.randint(len(lat), (30000,), device=lat.device, generator=g)
        span = self._ar_len() if self._ar_len() > 0 else self._path_len()  # direct head: offsets over its whole range
        x = (a + torch.randint(-span, span + 1, (len(a),), device=lat.device, generator=g)).clamp(0, len(lat) - 1)
        keep = (demo[x] == demo[a]) & (x != a)
        a, x = a[keep], x[keep]
        n = self.cfg.lifelong.latent_pred_basis_new
        ceiling = self._get_latent_head().grow(lat[x] - lat[a], n)
        print(f"[info] SeedDriftER flow head: basis + {n} directions of task {task_id} ({int(self.latent_head.k)} in total), "
              f"its single-step offsets through the basis lose {ceiling:.2f} (median, relative)")

    def _seed_partners(self):
        """For every seed (index into all past seeds) the other seeds of its demo."""
        out, base = [], 0
        for ds, e in zip(self.datasets, self.store):
            demo, _ = demo_and_time(ds)
            d = demo[e["seeds"].cpu()]
            for k in range(len(d)):
                out.append([base + int(m) for m in torch.nonzero(d == d[k]).squeeze(1) if int(m) != k])
            base += len(d)
        n_pairs = sum(len(p) for p in out)
        print(f"[info] SeedDriftER AR generator: {n_pairs} ordered seed pairs within demos "
              f"({sum(1 for p in out if p)} of {len(out)} seeds have a partner)")
        return out

    @torch.no_grad()
    def _ar_chain(self, z, a, b, prop, steps, to_last_step, code=None):
        """
        Steps of at most latent_pred_ar_len frames from frame a toward frame b (index tensors into prop / steps / code),
        each from the head's own sample of the previous one, starting at latent z. to_last_step: stop one step short
        (the caller trains that step, pushforward); else run to b. Returns the latent and the frame reached.
        """
        L, n_steps = self._ar_len(), self.cfg.lifelong.get("latent_pred_sample_steps", 10)
        z, cur = z.clone(), a.clone()
        anchor = z.clone()  # the chain's start latent (lifelong.latent_pred_anchor)
        while True:
            rem = b - cur
            i = torch.nonzero(rem.abs() > L if to_last_step else rem != 0).squeeze(1)
            if len(i) == 0:
                return z, cur
            nxt = cur[i] + rem[i].clamp(-L, L)
            c = self._flow_cond(z[i], prop[cur[i]], prop[nxt], action_paths(steps, cur[i], nxt, L), nxt - cur[i],
                                None if code is None else code[cur[i]].detach(), anchor=anchor[i])
            z[i] = z[i] + self.latent_head.sample(c, n_steps)
            cur[i] = nxt

    def _ar_last_step(self, z, a, b, prop, steps, code=None):
        """
        Condition of the last step of the chain a -> b (single steps: from z itself, with its gradient); with
        latent_pred_ar_len 0 the direct step a -> b with the whole action path.
        """
        if self._ar_len() == 0:
            return self._flow_cond(z, prop[a], prop[b], action_paths(steps, a, b, self._path_len()), b - a,
                                   None if code is None else code[a]), z
        z_in, cur = self._ar_chain(z.detach(), a, b, prop, steps, to_last_step=True, code=code)
        z_in = torch.where((cur == a)[:, None], z, z_in)
        L = self._ar_len()
        return self._flow_cond(z_in, prop[cur], prop[b], action_paths(steps, cur, b, L), b - cur,
                               None if code is None else code[cur], anchor=z), z_in

    def _get_latent_head(self):
        if self.latent_head is None:
            R, P = self._image_dim(), self._prop_dim()
            width = self.cfg.lifelong.latent_pred_width
            if self._flow():
                d_cond = R + 2 * P + self._path_len() * self.cfg.shape_meta.ac_dim + 1 + self._code_dim()
                if self._anchor():
                    d_cond += R
                basis_new = self.cfg.lifelong.get("latent_pred_basis_new", 0)
                if basis_new > 0:
                    self.latent_head = BasisFlowHead(R, d_cond, width, basis_new * self.n_tasks).to(self.cfg.device)
                else:
                    self.latent_head = FlowOffsetHead(R, d_cond, width).to(self.cfg.device)
            else:
                n_act = self.policy.horizon * self.cfg.shape_meta.ac_dim
                self.latent_head = LatentHead(R + 2 * P + n_act + 1, R, width).to(self.cfg.device)
        return self.latent_head

    def _anchor(self):
        """lifelong.latent_pred_anchor: the chain's start latent (the seed through the current encoder) is an input of every step."""
        return self._flow() and self.cfg.lifelong.get("latent_pred_anchor", False)

    def _flow_cond(self, z_s, prop_s, prop_x, path, dt, code=None, anchor=None):
        """
        Flow head condition: seed latent, proprio of seed and sample, normalized action path, signed steps / path_len,
        with lifelong.latent_pred_code_dim the code of the demo, and with lifelong.latent_pred_anchor the chain's start
        latent (z_s itself for a single step).
        """
        L = self._path_len()
        mask = (torch.arange(L, device=path.device)[None] < dt.abs().clamp(max=L)[:, None])[..., None]
        path = self.policy.dp.normalizer["action"].normalize(path) * mask
        parts = [z_s, prop_s, prop_x, path.flatten(1), dt.float()[:, None] / L]
        if code is not None:
            parts.append(code)
        if self._anchor():
            parts.append(z_s if anchor is None else anchor)
        return torch.cat(parts, 1)

    def _seed_neighbors(self):
        """
        lifelong.latent_pred_seed_pairs: for every seed of every past task the next (else the previous) seed of its demo
        at most latent_pred_path_len steps away, with the action path and signed steps to it. Returns per task a Subset
        of the neighbours (the seed itself where there is none; masked by seed_nb_valid).
        """
        L, dev = self._path_len(), self.cfg.device
        sets, valid, paths, dsteps = [], [], [], []
        for ds, e in zip(self.datasets, self.store):
            demo, _ = demo_and_time(ds)
            s = e["seeds"].cpu()
            d = demo[s]
            nxt, prv = torch.cat([s[1:], s[-1:]]), torch.cat([s[:1], s[:-1]])
            same_n = torch.cat([d[1:] == d[:-1], torch.tensor([False])]) & (nxt - s <= L)
            same_p = torch.cat([torch.tensor([False]), d[1:] == d[:-1]]) & (s - prv <= L)
            nb = torch.where(same_n, nxt, torch.where(same_p, prv, s))
            paths.append(action_paths(e["actions"][:, 0].to(dev), s.to(dev), nb.to(dev), L))
            dsteps.append((nb - s).to(dev))
            valid.append((same_n | same_p).to(dev))
            sets.append(Subset(ds, nb.tolist()))
        self.seed_nb_valid, self.seed_nb_path, self.seed_nb_dsteps = torch.cat(valid), torch.cat(paths), torch.cat(dsteps)
        print(f"[info] SeedDriftER flow head: {int(self.seed_nb_valid.sum())} of {len(self.seed_nb_valid)} seeds have a "
              f"neighbouring seed within {L} steps (mean |dt| {self.seed_nb_dsteps[self.seed_nb_valid].abs().float().mean():.1f})")
        return sets

    def _setup_flow_paths(self):
        """Action paths and signed steps from every replayed latent's seed to it (temporal seeds: same demo)."""
        L, dev = self._path_len(), self.cfg.device
        paths, dsteps = [], []
        for e in self.store:
            ns = torch.nonzero(self._nonseed(e)).squeeze(1)
            s = e["seeds"][e["assign"][ns]]
            paths.append(action_paths(e["actions"][:, 0].to(dev), s.to(dev), ns.to(dev), L))
            dsteps.append((ns - s).to(dev))
        self.lat_path, self.lat_dsteps = torch.cat(paths), torch.cat(dsteps)
        print(f"[info] SeedDriftER flow head: action paths of {len(self.lat_dsteps)} replayed latents, mean |dt| "
              f"{self.lat_dsteps.abs().float().mean():.1f} steps, {int((self.lat_dsteps.abs() > L).sum())} longer than {L} (cut)")

    @torch.no_grad()
    def _setup_self_replay(self):
        """
        lifelong.latent_pred_self_replay: offsets of all replayed latents sampled from the head as it is at the start of
        the task, with the seed latents of the encoder at that time; extra flow targets during the task, so the head keeps
        the old tasks' dynamics (each offset at most one task old).
        """
        R, P = self._image_dim(), self._prop_dim()
        was_training = self.policy.training
        self.policy.eval()
        cur = torch.cat([self.policy.encode_latents(d)[0].float() for d in self.seed_batches])
        self.policy.train(was_training)
        code = None if self.old_code is None else self.old_code[self.old_base[self.lat_task] + self.lat_sample]
        chained = self._ar_len() > 0 and self.cfg.lifelong.get("latent_pred_self_replay_chained", False)
        keep = torch.nonzero(self.lat_same).squeeze(1)  # hybrid: members of another demo's seed have no action path
        if self._ar_len() > 0 and not chained:  # single steps only: members at most ar_len frames from their seed
            keep = keep[self.lat_dsteps[keep].abs() <= self._ar_len()]
        n_steps = self.cfg.lifelong.get("latent_pred_sample_steps", 10)
        conds, ys = [], []
        # in chunks, and the conditions kept in fp16: one condition tensor of all members (2048-d latent twice with the
        # anchor) ran out of GPU memory at the start of task 9 next to another run's evaluation (sg10s_ar16anchor)
        for i in range(0, len(keep), 4096):
            k = keep[i: i + 4096]
            if chained:
                # lifelong.latent_pred_self_replay_chained: every member, the last step of the head's own chain from the
                # seed (the step the head trains on); for members within one step the same condition as below
                c, _ = self._ar_last_step(cur[self.lat_seed[k], :R], self.seed_g[self.lat_seed[k]],
                                          self.old_base[self.lat_task[k]] + self.lat_sample[k], self.old_prop,
                                          self.old_steps, self.old_code)
            else:
                c = self._flow_cond(cur[self.lat_seed[k], :R], cur[self.lat_seed[k], R:R + P], self.lat_low[k, :P],
                                    self.lat_path[k], self.lat_dsteps[k], None if code is None else code[k])
            ys.append(self._get_latent_head().sample(c, n_steps, self.lat_gen))
            conds.append(c.half())
        self.sr_cond, self.sr_y = torch.cat(conds), torch.cat(ys)
        print(f"[info] SeedDriftER flow head: {len(self.sr_cond)} self-replay targets sampled")

    def _old_flow_loss(self, data, cond, n_cur, sidx, nb_obs, nb_index=None):
        """Flow loss on old tasks: neighbouring seed pairs encoded now (seed_pairs) and self-replay targets."""
        R, P = self._image_dim(), self._prop_dim()
        cond = cond if self._encoder_grad() else cond.detach()
        terms = []
        if nb_obs is not None and self._ar_len() > 0:
            # a random other seed of the demo, chained (both encoded now: seed online, partner with the EMA target)
            obs = self.policy._dp_batch({"obs": self.map_tensor_to_device(nb_obs), "task_emb": data["task_emb"][n_cur:],
                                         "actions": data["actions"][n_cur:]})["obs"]
            with torch.no_grad():
                zn = self._get_target_encoder()(self.policy.dp.normalizer.normalize(obs))
            a, b = self.seed_g[sidx], self.seed_g[nb_index]
            v = a != b
            if v.any():
                c, z_in = self._ar_last_step(cond[n_cur:, :R][v], a[v], b[v], self.old_prop, self.old_steps,
                                             self.old_code)
                terms.append(self.latent_head.loss(c, zn[v, :R] - z_in.detach()))
        elif nb_obs is not None:
            v = self.seed_nb_valid[sidx]
            if v.any():
                obs = self.policy._dp_batch({"obs": self.map_tensor_to_device(nb_obs), "task_emb": data["task_emb"][n_cur:],
                                             "actions": data["actions"][n_cur:]})["obs"]
                with torch.no_grad():
                    zn = self._get_target_encoder()(self.policy.dp.normalizer.normalize(obs))[v]
                zs = cond[n_cur:][v]
                c = self._flow_cond(zs[:, :R], zs[:, R:R + P], zn[:, R:R + P], self.seed_nb_path[sidx[v]],
                                    self.seed_nb_dsteps[sidx[v]])
                terms.append(self.latent_head.loss(c, zn[:, :R] - zs[:, :R].detach()))
        if self.sr_cond is not None:
            i = torch.randint(len(self.sr_cond), (len(sidx),), device=self.sr_cond.device, generator=self.lat_gen)
            terms.append(self.latent_head.loss(self.sr_cond[i].float(), self.sr_y[i]))
        return sum(terms) if terms else torch.zeros((), device=cond.device)

    def _save_or_load_latent_head(self, task_id):
        """Saved at the end of every task; a resumed run reloads the head of its last finished task."""
        path = os.path.join(self.experiment_dir, "seed_drift", f"latent_head_task{task_id}.pt")
        if os.path.exists(path):
            self._get_latent_head().load_state_dict(torch.load(path, map_location=self.cfg.device))
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(self._get_latent_head().state_dict(), path)
        if self._code_dim() > 0:
            path = os.path.join(self.experiment_dir, "seed_drift", f"demo_codes_task{task_id}.pt")
            if os.path.exists(path):
                self.code_tables[task_id] = torch.load(path, map_location=self.cfg.device)
            else:
                torch.save(self.code_tables[task_id].detach().cpu(), path)
            self.code_tables[task_id] = self.code_tables[task_id].detach().clone().to(self.cfg.device)
            self.cur_codes = None
        if self._shape_dt() > 0:
            path = os.path.join(self.experiment_dir, "seed_drift", f"shape_head_task{task_id}.pt")
            if os.path.exists(path):
                self._get_shape_head().load_state_dict(torch.load(path, map_location=self.cfg.device))
            else:
                torch.save(self._get_shape_head().state_dict(), path)

    def _bridge_on(self):
        return self.cfg.lifelong.get("bridge", False)

    def _get_bridge(self):
        if self.bridge is None:
            self.bridge = BridgeHead(self._image_dim(), self._prop_dim(), self.cfg.shape_meta.ac_dim,
                                     len(self._get_latent_head().V), self.cfg.lifelong.get("bridge_side", 128)).to(self.cfg.device)
        return self.bridge

    def _bridge_brackets(self, j):
        """
        Replayed members of task j strictly between two consecutive seeds of their demo, at most bridge_side steps from
        each: frames and the two seeds (indices into the task's seeds, the earlier first).
        """
        e, side = self.store[j], self._get_bridge().side
        demo = demo_and_time(self.datasets[j])[0].to(self.cfg.device)
        seeds = e["seeds"]
        x = torch.nonzero(self._nonseed(e)).squeeze(1)
        a = e["assign"][x]
        b = (a + 2 * (x > seeds[a]).long() - 1).clamp(0, len(seeds) - 1)
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        ok = (lo != hi) & (demo[seeds[b]] == demo[x]) & (x - seeds[lo] <= side) & (seeds[hi] - x <= side)
        return x[ok], lo[ok], hi[ok]

    @torch.no_grad()
    def _bridge_old_targets(self, k_old):
        """
        Self-replay of the bridge on the bracketed members of all old tasks: its outputs before this fit, from the old
        seeds encoded now (directions added since its last fit: 0). Returns seed indices (into seed_g), frames (global)
        and targets.
        """
        R, bridge = self._image_dim(), self._get_bridge().eval()
        was_training = self.policy.training
        self.policy.eval()
        cur = torch.cat([self.policy.encode_latents(d)[0].float()[:, :R] for d in self.seed_batches])
        self.policy.train(was_training)
        s1, s2, x, seed_base = [], [], [], 0
        for j in range(len(self.store) - 1):
            xj, lo, hi = self._bridge_brackets(j)
            s1.append(lo + seed_base)
            s2.append(hi + seed_base)
            x.append(xj + self.old_base[j])
            seed_base += len(self.store[j]["seeds"])
        s1, s2, x = torch.cat(s1), torch.cat(s2), torch.cat(x)
        y = torch.zeros(len(x), len(self.latent_head.V), device=x.device)
        for i in range(0, len(x), 512):
            sl = slice(i, i + 512)
            y[sl, :k_old] = bridge(cur[s1[sl]], cur[s2[sl]], self.old_prop, self.old_steps, self.seed_g[s1[sl]],
                                   self.seed_g[s2[sl]], x[sl])[:, :k_old]
        return cur, s1, s2, x, y

    def _fit_bridge(self, task_id, dataset):
        """
        lifelong.bridge: head-only training of the BridgeHead (own Adam, lr 3e-4, bridge_steps) on the finished task's
        stored latents, brackets as the paired seeds lay them (1 / seed_per_demo of a demo apart +- 0.1, anywhere in the
        demo), target the latent's offset from the interpolation in the flow head's basis; from the second task on half
        of every batch is self-replay of the old tasks (_bridge_old_targets). Saved per task, reloaded on resume.
        """
        path = os.path.join(self.experiment_dir, "seed_drift", f"bridge_task{task_id}.pt")
        bridge = self._get_bridge()
        self._setup_ar_tables()
        if os.path.exists(path):
            saved = torch.load(path, map_location=self.cfg.device)
            bridge.load_state_dict(saved["state"])
            bridge.eval()
            self.bridge_k = saved["k"]
            print(f"[info] SeedDriftER bridge of task {task_id} loaded from {path}")
            return
        R, dev, side = self._image_dim(), self.cfg.device, bridge.side
        k = int(self.latent_head.k)
        V = self.latent_head.V[:k]
        z_new = self.store[task_id]["cond"][:, :R].float()
        base = self.old_base[task_id]
        demo = demo_and_time(dataset)[0].to(dev)
        length = torch.bincount(demo)
        start = torch.cumsum(length, 0) - length
        frac = 1 / self.cfg.lifelong.get("seed_per_demo", 2)
        g = torch.Generator(device=dev).manual_seed(self.cfg.seed * 1000 + task_id)

        def new_batch(n):
            d = torch.randint(len(length), (2 * n,), device=dev, generator=g)
            L = length[d]
            gap = (L.float() * (frac - 0.1 + 0.2 * torch.rand(len(d), device=dev, generator=g))).long().clamp(min=2)
            e1 = start[d] + (torch.rand(len(d), device=dev, generator=g) * (L - gap).float()).long()
            e2 = e1 + gap
            x = e1 + 1 + (torch.rand(len(d), device=dev, generator=g) * (gap - 1).float()).long()
            ok = torch.nonzero((x - e1 <= side) & (e2 - x <= side)).squeeze(1)[:n]
            e1, e2, x = e1[ok], e2[ok], x[ok]
            z1, z2 = z_new[e1], z_new[e2]
            return z1, z2, e1 + base, e2 + base, x + base, (z_new[x] - lerp(z1, z2, e1, e2, x)) @ V.T

        old = self._bridge_old_targets(self.bridge_k) if task_id > 0 else None
        if self.bridge_k == 0:
            bridge.scale.fill_(new_batch(4096)[-1].std().item())
        opt = torch.optim.Adam(bridge.parameters(), lr=3e-4)
        steps, n = self.cfg.lifelong.get("bridge_steps", 20000), 256 if old is None else 128
        total_new = total_old = 0.0
        t0 = time.time()
        bridge.train()
        for step in range(steps):
            z1, z2, e1, e2, x, y = new_batch(n)
            m = len(x)
            if old is not None:
                cur, s1, s2, xo, yo = old
                i = torch.randint(len(xo), (n,), device=dev, generator=g)
                z1, z2 = torch.cat([z1, cur[s1[i]]]), torch.cat([z2, cur[s2[i]]])
                e1, e2 = torch.cat([e1, self.seed_g[s1[i]]]), torch.cat([e2, self.seed_g[s2[i]]])
                x, y = torch.cat([x, xo[i]]), torch.cat([y, yo[i, :k]])
            err = ((bridge(z1, z2, self.old_prop, self.old_steps, e1, e2, x)[:, :k] - y) / bridge.scale).pow(2).mean(1)
            loss_new, loss_old = err[:m].mean(), err[m:].mean() if old is not None else torch.zeros((), device=dev)
            opt.zero_grad()
            (0.5 * (loss_new + loss_old) if old is not None else loss_new).backward()
            opt.step()
            total_new, total_old = total_new + loss_new.item(), total_old + loss_old.item()
            if (step + 1) % 2000 == 0:
                print(f"[info] SeedDriftER bridge on task {task_id}: step {step + 1} / {steps}, loss new {total_new / 2000:.4f}"
                      f", self-replay {total_old / 2000:.4f}, {time.time() - t0:.0f} s", flush=True)
                total_new = total_old = 0.0
        bridge.eval()
        self.bridge_k = k
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"state": bridge.state_dict(), "k": k}, path)

    @torch.no_grad()
    def _bridge_report(self, task_id):
        """
        Diagnostic only (raw frames of non-seed members, not replayed): error of the nearest seed, the interpolation and
        the bridge on the bracketed members of every task so far, through the encoder of now, relative to the members'
        latent variance (as experiments/05_ar_latent_dynamics/2026-12-13_spatial_ar_forgetting two_kin_study.py).
        """
        R, V = self._image_dim(), self.latent_head.V[:self.bridge_k]
        bridge = self._get_bridge().eval()
        parts = []
        for j in range(task_id + 1):
            x, lo, hi = self._bridge_brackets(j)
            seeds = self.store[j]["seeds"]
            frames, inv = torch.unique(torch.cat([x, seeds[lo], seeds[hi]]), return_inverse=True)
            z = self._encode(Subset(self.datasets[j], frames.cpu().tolist()))[0][:, :R][inv]
            z_x, z1, z2 = z.split(len(x))
            b = self.old_base[j]
            pred = torch.cat([bridge.latent(z1[i:i + 512], z2[i:i + 512], self.old_prop, self.old_steps, seeds[lo[i:i + 512]] + b,
                                            seeds[hi[i:i + 512]] + b, x[i:i + 512] + b, V) for i in range(0, len(x), 512)])
            var = (z_x - z_x.mean(0)).pow(2).sum(1).mean()
            nearest = torch.where((x - seeds[lo] <= seeds[hi] - x)[:, None], z1, z2)
            err = {name: ((p - z_x).pow(2).sum(1) / var).mean().item()
                   for name, p in [("seed", nearest), ("lerp", lerp(z1, z2, seeds[lo], seeds[hi], x)), ("bridge", pred)]}
            parts.append(f"task {j} age {task_id - j} ({len(x)}): " + " ".join(f"{k} {v:.3f}" for k, v in err.items()))
        print("[info] SeedDriftER bridge, bracketed members through the encoder of now:\n  " + "\n  ".join(parts), flush=True)

    @torch.no_grad()
    def _bridge_offsets(self, data, n_cur, nb_obs, sel, s_i, n_i, z_s, x):
        """
        Replay of members between their seed s_i and its partner seed n_i (adjacent seeds of one demo; z_s the seed's
        latent now; sel their rows in the seed batch): the bridge from both seeds encoded now, as offsets from z_s.
        """
        obs = self.policy._dp_batch({"obs": self.map_tensor_to_device(nb_obs), "task_emb": data["task_emb"][n_cur:],
                                     "actions": data["actions"][n_cur:]})["obs"]
        z_n = self.policy.dp.obs_encoder(self.policy.dp.normalizer.normalize(obs))[sel, :self._image_dim()]
        first = (s_i < n_i)[:, None]
        z1, z2 = torch.where(first, z_s, z_n), torch.where(first, z_n, z_s)
        e1, e2 = self.seed_g[torch.minimum(s_i, n_i)], self.seed_g[torch.maximum(s_i, n_i)]
        V = self.latent_head.V[:self.bridge_k]
        return self.bridge.latent(z1, z2, self.old_prop, self.old_steps, e1, e2, x, V) - z_s

    def _shape_dt(self):
        """lifelong.latent_shape_weight > 0: steps up to the shaping partner (needs latent_pred_weight > 0); else 0."""
        if self.cfg.lifelong.get("latent_shape_weight", 0.0) <= 0:
            return 0
        assert self.cfg.lifelong.get("latent_pred_weight", 0.0) > 0, "[error] latent_shape_weight needs latent_pred_weight"
        return self.cfg.lifelong.get("latent_shape_max_dt", 16)

    def _get_shape_head(self):
        if self.shape_head is None:
            R, P = self._image_dim(), self._prop_dim()
            n_act = self.policy.horizon * self.cfg.shape_meta.ac_dim
            self.shape_head = LatentHead(R + 2 * P + n_act + 1, R, self.cfg.lifelong.latent_pred_width).to(self.cfg.device)
        return self.shape_head

    def _shape_loss(self, zs, cur, near, crop_state):
        """
        lifelong.latent_shape_weight: the regression latent prediction of run lpv01 as an encoder-shaping loss next to the
        flow generator: F(x) predicted as F(s) + head(F(s), proprio of s and x, s's chunk up to x, dt) for x 1..shape_dt
        steps later, target from the EMA encoder; F(s) in the prediction pulls neighbouring frames together.
        lifelong.latent_shape_same_crop: the target encoder cuts the same random crop as the online encoder did for F(s)
        (torchvision RandomCrop draws one position per camera and call from the CPU generator; crop_state is its state
        before the online call). With independent crops run ss5_tr32_ar16shape_gen_sr collapsed.
        """
        policy, R, P = self.policy, self._image_dim(), self._prop_dim()
        x_obs = policy._dp_batch({"obs": near["obs"], "task_emb": cur["task_emb"], "actions": cur["actions"]})["obs"]
        with torch.no_grad():
            if self.cfg.lifelong.get("latent_shape_same_crop", False):
                torch.set_rng_state(crop_state)
            zx = self._get_target_encoder()(policy.dp.normalizer.normalize(x_obs))
        dt = near["dt"].float()
        act = policy.dp.normalizer["action"].normalize(policy._dp_batch(cur)["action"])
        act = act * (torch.arange(act.shape[1], device=act.device)[None, :, None] < dt[:, None, None])
        inp = torch.cat([zs[:, :R], zs[:, R:R + P], zx[:, R:R + P], act.flatten(1), dt[:, None] / self._shape_dt()], 1)
        pred = zs[:, :R] + self._get_shape_head()(inp)
        var = zx[:, :R].var(0).mean()
        self.shape_var = var if self.shape_var is None else 0.99 * self.shape_var + 0.01 * var
        loss = ((pred - zx[:, :R]) ** 2).mean() / self.shape_var
        lc = self.cfg.lifelong
        # PLDM's other terms (arXiv 2502.14819): decorrelation (here of the correlation matrix, scale-free), time
        # smoothness toward the near partner's target latent, inverse dynamics (the chunk s -> x from both latents)
        if lc.get("latent_shape_cov_weight", 0.0) > 0:
            corr = torch.corrcoef(zs[:, :R].T)
            off = ~torch.eye(R, dtype=torch.bool, device=corr.device)
            loss = loss + lc.latent_shape_cov_weight * (corr[off] ** 2).mean()
        if lc.get("latent_shape_time_weight", 0.0) > 0:
            loss = loss + lc.latent_shape_time_weight * ((zs[:, :R] - zx[:, :R]) ** 2).mean() / self.shape_var
        if lc.get("latent_shape_idm_weight", 0.0) > 0:
            pred_act = self._get_idm_head()(torch.cat([zs[:, :R], zx[:, :R], dt[:, None] / self._shape_dt()], 1))
            mask = (torch.arange(act.shape[1], device=act.device)[None, :, None] < dt[:, None, None]).float()
            loss = loss + lc.latent_shape_idm_weight * (((pred_act.view_as(act) - act) ** 2) * mask).sum() / (
                mask.sum() * act.shape[2])
        return loss

    def _get_idm_head(self):
        """lifelong.latent_shape_idm_weight: inverse dynamics, the (masked) chunk from s to x given F(s), F(x), dt."""
        if self.idm_head is None:
            R, n_act = self._image_dim(), self.policy.horizon * self.cfg.shape_meta.ac_dim
            self.idm_head = LatentHead(2 * R + 1, n_act, self.cfg.lifelong.latent_pred_width).to(self.cfg.device)
        return self.idm_head

    def _get_target_encoder(self):
        if self.target_encoder is None:
            self.target_encoder = copy.deepcopy(self.policy.dp.obs_encoder).train(self._aux_train_crop())
            for q in self.target_encoder.parameters():
                q.requires_grad = False
        return self.target_encoder

    def _aux_train_crop(self):
        """
        lifelong.latent_pred_train_crop: the latent prediction loss (seed latent, variance term, EMA targets) on the
        encoder in train mode (random crop), as the policy sees the current task. In eval mode (center crop, the
        default) the variance term inflated only the center-crop features and the newest task failed at evaluation
        (../2026-11-26_tr32_failure_analysis: task 4 closed loop 2 / 20 center crop vs 10 / 20 random crop).
        """
        return self.cfg.lifelong.get("latent_pred_train_crop", False)

    @torch.no_grad()
    def _update_target_encoder(self):
        m = self.cfg.lifelong.latent_pred_target_momentum
        for t, o in zip(self.target_encoder.parameters(), self.policy.dp.obs_encoder.parameters()):
            t.mul_(m).add_(o.detach(), alpha=1 - m)

    def _latent_pred_loss(self, cur, partner, near=None):
        """
        Prediction error of F(x) from F(s) + head(...), relative to a running mean (momentum 0.99) of the batches' mean
        per-dimension variance of F(x). The target F(x) comes from an EMA copy of the encoder (momentum
        latent_pred_target_momentum, as BYOL): with the online encoder as target (705ebdc, runs
        ss_offset_grad_spatial5_lp01 / _lp10) the image latents collapsed (std ~1e-4 instead of ~0.15), and dividing by
        the batch's own variance gave loss spikes up to ~2500. The EMA target alone still shrank the latents (std 0.003
        vs 0.021 without the loss after 500 steps): the loss rewards removing what the head cannot predict from the
        motion. latent_pred_std_floor > 0 adds a VICReg variance term, mean_j relu(1 - std_j(F(s)) / floor) over the
        image dims of the batch. Returns (this loss, the shaping loss of _shape_loss or 0).
        """
        policy, enc = self.policy, self.policy.dp.obs_encoder
        zero = torch.zeros((), device=cur["actions"].device)
        if cur["actions"].shape[0] < 2:
            # the batch std of a single sample is NaN (n - 1 = 0): the last batch of an epoch can have one sample
            # (ss10_t1_gen_sr went NaN in task 5 this way)
            return zero, zero
        R, P = self._image_dim(), self._prop_dim()
        s_batch = policy._dp_batch(cur)
        x_obs = policy._dp_batch({"obs": partner["obs"], "task_emb": cur["task_emb"], "actions": cur["actions"]})["obs"]
        crop_state = torch.get_rng_state()  # lifelong.latent_shape_same_crop
        if self._aux_train_crop():
            zs = enc(policy.dp.normalizer.normalize(s_batch["obs"]))
        else:
            enc.eval()
            zs = enc(policy.dp.normalizer.normalize(s_batch["obs"]))
            enc.train()
        with torch.no_grad():
            zx = self._get_target_encoder()(policy.dp.normalizer.normalize(x_obs))
        self.latent_std = zs[:, :R].detach().std(0).mean()
        if self._flow():
            # the encoder learns through the condition only: with F(s) in the target too it collapsed (smoke_flowgen:
            # latent std 0.002), since all-zero offsets make the flow trivial
            z_head = zs if self._encoder_grad() else zs.detach()
            if self._ar_len() > 0:
                # chains of steps <= ar_len frames toward partners up to latent_pred_max_dt away (pushforward: only the
                # last step is trained, from the head's own rollout; single steps keep the encoder gradient)
                a = partner["index"]
                c, z_in = self._ar_last_step(z_head[:, :R], a, a + partner["dt"], self.cur_prop, self.cur_steps,
                                             self._cur_code_table())
                loss = self.latent_head.loss(c, zx[:, :R] - z_in.detach())
            else:
                c = self._flow_cond(z_head[:, :R], z_head[:, R:R + P], zx[:, R:R + P], partner["path"], partner["dt"])
                loss = self.latent_head.loss(c, zx[:, :R] - zs[:, :R].detach())
        else:
            dt = partner["dt"].float()
            act = policy.dp.normalizer["action"].normalize(s_batch["action"])
            act = act * (torch.arange(act.shape[1], device=act.device)[None, :, None] < dt[:, None, None])
            inp = torch.cat([zs[:, :R], zs[:, R:R + P], zx[:, R:R + P], act.flatten(1),
                             dt[:, None] / self.cfg.lifelong.latent_pred_max_dt], 1)
            pred = zs[:, :R] + self.latent_head(inp)
            var = zx[:, :R].var(0).mean()
            self.aux_var = var if self.aux_var is None else 0.99 * self.aux_var + 0.01 * var
            loss = ((pred - zx[:, :R]) ** 2).mean() / self.aux_var
        if self.cfg.lifelong.get("latent_pred_variance_only", False):
            loss = 0.0 * loss  # control: only the variance term below, same compute
        floor = self.cfg.lifelong.get("latent_pred_std_floor", 0.0)
        if floor > 0:
            loss = loss + torch.relu(1 - zs[:, :R].std(0) / floor).mean()
        return loss, (self._shape_loss(zs, cur, near, crop_state) if near is not None else zero)

    def _encoder_grad(self):
        return self.cfg.lifelong.get("latent_pred_encoder_grad", True)

    def _add_latent_pred_loss(self, loss, cur, partner, near=None):
        near = None if near is None else self.map_tensor_to_device(near)
        aux, shape = self._latent_pred_loss(self.map_tensor_to_device(cur), self.map_tensor_to_device(partner), near)
        if self.n_steps == 1:
            print(f"[info] SeedDriftER: latent prediction loss at the first step of the task {aux.item():.4f} "
                  f"(policy loss {loss.item():.4f}, shaping loss {shape.item():.4f})")
        self.aux_sum, self.aux_n = self.aux_sum + aux.item(), self.aux_n + 1
        self.shape_sum += shape.item()
        if self.aux_n == 500:
            print(f"[info] SeedDriftER: latent prediction loss, mean of the last 500 steps {self.aux_sum / 500:.4f}, "
                  f"shaping loss {self.shape_sum / 500:.4f}, "
                  f"image latent std {self.latent_std.item():.4f} (collapse check; ~0.13-0.16 without the loss)")
            self.aux_sum, self.aux_n, self.shape_sum = 0.0, 0, 0.0
        if os.environ.get("SDR_NAN_DEBUG"):
            getattr(self, "dbg_parts", {}).update({"latent_pred_loss": aux.item()})
        return loss + self.cfg.lifelong.latent_pred_weight * aux + self.cfg.lifelong.get("latent_shape_weight", 0.0) * shape

    def _nan_debug(self, loss):
        """SDR_NAN_DEBUG=1: every 50 steps (and at the first non-finite value, then stop) the loss, the gradient norms
        of policy and latent head (before clipping), the largest generated offset and seed latent of the step."""
        def gnorm(params):
            g = [p.grad.norm() for p in params if p.grad is not None]
            return torch.stack(g).norm().item() if g else 0.0
        pol = gnorm(self.policy.parameters())
        head = gnorm(self.latent_head.parameters()) if self.latent_head is not None else 0.0
        info = (f"[nan-debug] step {self.n_steps} loss {loss.item():.4f} grad norm policy {pol:.1f} head {head:.1f} "
                f"max|offset| {getattr(self, 'dbg_off_max', float('nan')):.2f} max|seed latent| "
                f"{getattr(self, 'dbg_seed_max', float('nan')):.2f}")
        finite = math.isfinite(loss.item()) and math.isfinite(pol) and math.isfinite(head)
        if not finite or self.n_steps % 50 == 0:
            print(info, getattr(self, "dbg_parts", {}), flush=True)
        if not finite:
            raise RuntimeError("[nan-debug] first non-finite loss or gradient")

    def _optimizer_step(self, loss, logged_loss):
        """Logged (train loss in the epoch lines): the policy loss without the auxiliary latent prediction."""
        (self.loss_scale * loss).backward()
        if os.environ.get("SDR_NAN_DEBUG"):
            self._nan_debug(loss)
        if self.cfg.train.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.train.grad_clip)
        self.optimizer.step()
        if self.target_encoder is not None:
            self._update_target_encoder()
        return logged_loss.item()

    def observe(self, data):
        if self.cfg.lifelong.drift_compensation == "patch_grad":
            return patch_replay.observe(self, data)
        if self.cfg.lifelong.get("world_continuous"):
            partner = data.pop("partner")
            logged = self._observe_policy(data)
            self.continuous.step(self, data, partner)
            return logged
        return self._observe_policy(data)

    def _observe_policy(self, data):
        partner = data.pop("partner", None)
        near = data.pop("shape_partner", None)
        if self.seed_loader is None:
            if partner is None:
                return Sequential.observe(self, data)
            self.n_steps += 1
            data = self.map_tensor_to_device(data)
            self.optimizer.zero_grad()
            loss = self.policy.compute_loss(data)
            return self._optimizer_step(self._add_latent_pred_loss(loss, data, partner, near), loss)
        cur = data
        mode = self.cfg.lifelong.drift_compensation
        per_step = mode.endswith("_grad")
        if (not per_step or self._offset_map_on()) and self.n_steps > 0 and self.n_steps % self.cfg.lifelong.refit_every == 0:
            self._refit()
        self.n_steps += 1
        buf = next(self.seed_loader)
        sidx = buf.pop("seed_index").to(self.cfg.device)
        nb_obs = buf.pop("neighbor_obs", None)
        nb_index = buf.pop("neighbor_index", None)
        nb_index = None if nb_index is None else nb_index.to(self.cfg.device)
        prev_obs, next_obs = buf.pop("prev_obs", None), buf.pop("next_obs", None)
        n_cur = data["actions"].shape[0]
        data = self.map_tensor_to_device(merge_datas(data, buf))
        self.optimizer.zero_grad()
        if per_step:
            policy = self.policy
            batch = policy._dp_batch(data)
            nobs = policy.dp.normalizer.normalize(batch["obs"])
            cond = policy.dp.obs_encoder(nobs)  # current + seeds
            cnt = self.seed_count[sidx]
            valid = cnt > 0  # seeds whose cluster has non-seed members
            if mode == "raw_grad":  # plain ER on the raw seeds, no latent replay
                valid = torch.zeros_like(valid)
            r = (torch.rand(len(sidx), generator=self.lat_gen, device=sidx.device) * cnt.clamp(min=1)).long()
            mem = self.member_order[(self.seed_start[sidx] + r)[valid]]
            seed_img = cond[n_cur:, : self._image_dim()][valid]
            # the member's task embedding part is its seed's from this step (same task): with
            # policy.project_language the projection keeps training and the stored one goes stale
            P = self._prop_dim()
            low = torch.cat([self.lat_low[mem][:, :P], cond[n_cur:, self._image_dim() + P:][valid]], 1)
            lat_act = self.lat_actions[mem]
            if mode == "gen_grad":
                seed_lat = None
                if self._gen_input_current():
                    # the step's seeds through the encoder of now in eval mode (center crop, as the stored latents)
                    enc = policy.dp.obs_encoder
                    enc.eval()
                    with torch.no_grad():
                        seed_lat = enc({k: v[n_cur:] for k, v in nobs.items()})[:, : self._image_dim()][valid]
                    enc.train()
                off, a_gen, p_gen = self._generate(mem, seed_lat=seed_lat)
                if a_gen is not None:  # joint: generated action chunk and proprio
                    lat_act = a_gen.reshape(lat_act.shape)
                    keep = self.cfg.lifelong.get("gen_action_dct_keep", 0)
                    if keep > 0:
                        lat_act = smooth_action_chunks(lat_act, keep)
                    low = torch.cat([p_gen, low[:, self._prop_dim():]], 1)
            elif mode == "world_grad":
                if not self.cfg.lifelong.get("world_continuous"):
                    world_replay.adapt(self)
                off = world_replay.replay(self, seed_img.detach(), mem)
            elif mode == "pred_grad":
                R = self._image_dim()
                if self._ar_len() > 0:  # chained steps from the seed to the member
                    z0 = seed_img.detach()
                    x_g = self.old_base[self.lat_task[mem]] + self.lat_sample[mem]
                    same = self.lat_same[mem]  # hybrid: members of another demo's seed get noise instead
                    off = torch.zeros_like(z0)
                    chain = same
                    if self._bridge_on() and nb_obs is not None and self.bridge_k > 0:
                        # members between their seed and the partner seed of this step (paired: always the other
                        # seed of the demo) get the bridge from both, the rest the AR chain
                        s_i, n_i = sidx[valid], nb_index[valid]
                        e1, e2 = self.seed_g[torch.minimum(s_i, n_i)], self.seed_g[torch.maximum(s_i, n_i)]
                        side = self.bridge.side
                        br = same & ((s_i - n_i).abs() == 1) & (x_g > e1) & (x_g < e2) & (x_g - e1 <= side) & (e2 - x_g <= side)
                        if br.any():
                            off[br] = self._bridge_offsets(data, n_cur, nb_obs, torch.nonzero(valid).squeeze(1)[br],
                                                           s_i[br], n_i[br], z0[br], x_g[br])
                        chain = same & ~br
                        if self.n_steps == 1:
                            print(f"[info] SeedDriftER: first step of the task, {int(br.sum())} of {len(br)} replayed "
                                  f"members from the bridge, {int(chain.sum())} from the AR chain")
                    if chain.any():
                        z, _ = self._ar_chain(z0[chain], self.seed_g[self.lat_seed[mem[chain]]], x_g[chain], self.old_prop,
                                              self.old_steps, code=self.old_code, to_last_step=False)
                        off[chain] = z - z0[chain]
                    # not "near": observe's shaping partner batch has that name
                    near_seed = self.lat_near[mem]
                    if near_seed.any() and self.cfg.lifelong.get("near_seed_offsets", "noise") == "noise":
                        off[near_seed] = self._step_offsets("noise_grad", mem[near_seed])  # "seed": offset 0
                    far = ~same & ~near_seed
                    if far.any():
                        if self.cfg.lifelong.get("cross_demo_offsets", "noise") == "gen":
                            off[far] = self._generate(mem[far])[0]
                        else:
                            off[far] = self._step_offsets("noise_grad", mem[far])
                else:
                    c = self._flow_cond(seed_img.detach(), cond[n_cur:, R:R + P][valid].detach(),
                                        self.lat_low[mem][:, :P], self.lat_path[mem], self.lat_dsteps[mem])
                    off = self.latent_head.sample(c, self.cfg.lifelong.get("latent_pred_sample_steps", 10), self.lat_gen)
                if self.cfg.lifelong.get("latent_pred_keep_seed_agentview", False):
                    # the replayed member keeps its seed's agentview latent, only the other cameras (wrist) get the
                    # generated offset: on Object the generated agentview part decayed and pulled old tasks' replay
                    # toward the newest tasks' scenes (analysis/latent_visualization, results/object_ar32_paired)
                    if not hasattr(self, "first_camera_dims"):
                        self.first_camera_dims = self.policy.latent_dims()[self.cfg.data.obs.modality.rgb[0]]
                    off = off.clone()
                    off[:, : self.first_camera_dims] = 0
                if os.environ.get("SDR_NAN_DEBUG"):
                    self.dbg_off_max = off.abs().max().item()
                    self.dbg_seed_max = seed_img.detach().abs().max().item()
            elif mode == "lerp_grad":
                off = self._lerp_offsets(data, n_cur, prev_obs, next_obs, valid, mem, seed_img.detach())
            elif mode != "oracle_grad":
                off = self._step_offsets(mode, mem)
            if self._offset_map_on():
                off = self._map_offsets(off, self.lat_task[mem])
            if mode == "oracle_grad":
                lat, lat_act = self._oracle_latents()
            else:
                # lifelong.member_encoder_grad=false: the replayed members train the U-Net only, the encoder learns old
                # tasks from the raw seeds with their own actions (as oracle_grad), not a seed frame toward its members'
                if not self.cfg.lifelong.get("member_encoder_grad", True):
                    seed_img = seed_img.detach()
                lat = torch.cat([seed_img + off, low], dim=1)
            global_cond = torch.cat([cond, lat], dim=0)
            actions = torch.cat([batch["action"], lat_act], dim=0)
            loss = policy.dp.compute_loss_from_global_cond(global_cond, policy.dp.normalizer["action"].normalize(actions))
            if os.environ.get("SDR_NAN_DEBUG"):
                self.dbg_parts = {"policy_loss": loss.item(), "cond_finite": bool(torch.isfinite(cond).all()),
                                  "cond_max": cond.detach().abs().max().item(),
                                  "replayed_finite": bool(torch.isfinite(lat).all()),
                                  "actions_norm_max": policy.dp.normalizer["action"].normalize(actions).abs().max().item()}
            w = self.cfg.lifelong.get("seed_distill_weight", 0.0)
            if w > 0:
                distill = self._seed_distill_loss(nobs, n_cur, sidx)
                if self.n_steps == 1:
                    print(f"[info] SeedDriftER: seed distillation loss at the first step of the task {distill.item():.4f}")
                loss = loss + w * distill
            total = loss
            if self._flow() and (nb_obs is not None or self.sr_cond is not None):
                old_loss = self._old_flow_loss(data, cond, n_cur, sidx, nb_obs, nb_index)
                if os.environ.get("SDR_NAN_DEBUG"):
                    self.dbg_parts["old_flow_loss"] = old_loss.item()
                total = loss + self.cfg.lifelong.latent_pred_weight * old_loss
        else:
            idx = self._next_latent_indices()
            cond = torch.cat([self.lat_img[idx], self.lat_low[idx]], dim=1)
            loss = self.policy.compute_loss_with_latent_replay(data, cond, self.lat_actions[idx])
            total = loss
        if partner is None:
            return self._optimizer_step(total, loss)
        return self._optimizer_step(self._add_latent_pred_loss(total, cur, partner, near), loss)
