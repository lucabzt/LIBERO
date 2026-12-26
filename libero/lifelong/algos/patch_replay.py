"""
drift_compensation=patch_grad: the generator works on the policy encoder's feature maps before their spatial averaging
(one token per camera, frame and map position, as the patch tokens of JEPA-style world models); the replayed latent is
its output averaged with the encoder's spatial embedding. Offline (experiments/07_patch_generator/2026-12-19_patch_generator_check) this
representation lost clearly less under encoder drift than the averaged latent.

AR-32's regime (run_ss10p_ar32_det.sh): hops of at most HOP frames chained from the seed, trained on the last hop of
the generator's own chain; current-task pairs up to lifelong.patch_max_dt frames apart during the task and in an
end-of-task fit (lifelong.patch_end_steps, half of every step self-replay); during the task also raw seed pairs of the
old tasks and self-replay targets drawn at the start of the task, equal weights. Unlike AR-32: deterministic regression
on the averaged latent (no flow, no PCA basis), own optimizer, targets from the encoder of now without gradient (the
encoder gets none from the generator, so no EMA target is needed).
"""
import math
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F
from torch.utils.data import DataLoader

from libero.lifelong.algos.er import merge_datas
from libero.lifelong.algos.latent_world import Block, path
from libero.lifelong.algos.offset_generator import ResMLP

HOP = 32
MOTION_TOKENS = 8


class QKNormBlock(Block):
    """latent_world.Block with queries and keys normalized per head. Without it the attention logits of a generator
    trained over many tasks grew without bound (ss10p_patch: the qkv biases x 10-30 by task 5, the last block's qkv
    weights x 14 within task 5's end-of-task fit, its loss rising from then on)."""

    def __init__(self, d):
        super().__init__(d)
        self.q_norm, self.k_norm = nn.LayerNorm(64), nn.LayerNorm(64)

    def forward(self, h):
        b, n, d = h.shape
        q, k, v = self.qkv(self.norm(h)).view(b, n, 3, d // 64, 64).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
        h = h + self.out(y.transpose(1, 2).reshape(b, n, d))
        return h + self.ff(h)


def keep_largest(residual, keep, frames, positions):
    """lifelong.patch_keep_positions: in every frame of the first camera (agentview) only the `keep` map positions with
    the largest predicted change keep their residual, the others stay the seed's map exactly; the wrist camera, which
    moves with the gripper, is not gated. The layout then comes from a real frame through the encoder of now, and the
    generator's averaging only reaches the positions where something moves (experiments/09_cross_run_diagnosis/2026-12-20_replay_metric_check,
    idea B; experiments/09_cross_run_diagnosis/2026-12-20_input_reliance: generated latents were told from real ones by their averaging)."""
    if not keep:
        return residual
    b, n, c = residual.shape
    first = frames * positions
    scene = residual[:, :first].reshape(b, frames, positions, c)
    top = scene.norm(dim=-1).topk(keep, dim=2).indices
    mask = torch.zeros(scene.shape[:3], device=residual.device, dtype=residual.dtype).scatter(2, top, 1.0)
    return torch.cat([(scene * mask[..., None]).reshape(b, first, c), residual[:, first:]], 1)


class PatchPredictor(nn.Module):
    """Map tokens of the start frame and motion tokens through a transformer, a residual on every map token."""

    def __init__(self, n_tokens, channels, prop_dim, d, depth):
        super().__init__()
        self.inp = nn.Linear(channels, d)
        self.motion = nn.Linear(HOP // MOTION_TOKENS * 7 + 7 + 2 + 2 * prop_dim, d)
        self.pos = nn.Parameter(torch.randn(1, n_tokens + MOTION_TOKENS, d) * 0.02)
        self.blocks = nn.Sequential(*[QKNormBlock(d) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, channels))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)
        self.register_buffer("gain", torch.tensor([1., 1., 1., 6., 6., 6., 1.]))

    def forward(self, maps, actions, dt, prop_start, prop_end):
        b, n = maps.shape[:2]
        a = actions * self.gain
        sign = dt.sign().float()[:, None]
        total = torch.cat([a.sum(1) * sign / 12, sign, dt.abs().float()[:, None] / HOP, prop_start, prop_end], 1)
        chunks = a.reshape(b, MOTION_TOKENS, -1)
        motion = self.motion(torch.cat([chunks, total[:, None].expand(-1, MOTION_TOKENS, -1)], 2))
        h = torch.cat([self.inp(maps), motion], 1) + self.pos
        return maps + keep_largest(self.out(self.blocks(h)[:, :n]), *self.gate)


class PatchMLP(nn.Module):
    """lifelong.patch_head=mlp: AR-32's ResMLP over all map tokens at once. Every token through a shared linear code,
    the codes of all tokens and the motion (the hop's whole action path, signed sum, |dt|, proprio of start and end)
    flattened into the MLP, its output decoded per token by a shared linear map into a residual (zero at the start)."""

    def __init__(self, n_tokens, channels, prop_dim, code, width):
        super().__init__()
        self.encode = nn.Linear(channels, code)
        self.net = ResMLP(n_tokens * code, HOP * 7 + 7 + 2 + 2 * prop_dim, n_tokens * code, width)
        self.decode = nn.Linear(code, channels)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)
        self.register_buffer("gain", torch.tensor([1., 1., 1., 6., 6., 6., 1.]))

    def forward(self, maps, actions, dt, prop_start, prop_end):
        b, n = maps.shape[:2]
        a = actions * self.gain
        sign = dt.sign().float()[:, None]
        motion = torch.cat([a.flatten(1), a.sum(1) * sign / 12, sign, dt.abs().float()[:, None] / HOP, prop_start,
                            prop_end], 1)
        residual = self.decode(self.net(self.encode(maps).flatten(1), motion).view(b, n, -1))
        return maps + keep_largest(residual, *self.gate)


@contextmanager
def capture(encoder):
    """The raw feature map of every camera's backbone, from the encoder's forward passes inside the block."""
    maps = {}
    hooks = [encoder.key_model_map[k].register_forward_hook(lambda module, inp, out, k=k: maps.__setitem__(k, out))
             for k in encoder.rgb_keys]
    try:
        yield maps
    finally:
        for hook in hooks:
            hook.remove()


def tokens(encoder, maps, n):
    """(n, cameras x frames x positions, channels), ordered as the latent: camera, then frame, then position."""
    return torch.cat([maps[k].flatten(2).transpose(1, 2).reshape(n, -1, maps[k].shape[1]) for k in encoder.rgb_keys], 1)


def pool(maps, emb):
    """The encoder's spatial_embedding aggregation of every camera and frame, concatenated as in the latent."""
    return (maps.unflatten(1, (-1, emb.shape[0])) * emb).mean(2).flatten(1)


def newest_step(algo, maps):
    """lifelong.seed_one_image: map tokens with every observation step's replaced by the newest one's, as a raw seed of which only
    that image is stored gives them: the generator starts from such maps for the current task's frames too."""
    if not algo._one_image():
        return maps
    t = maps.unflatten(1, (len(algo.policy.dp.obs_encoder.rgb_keys), algo.policy.n_obs_steps, -1))
    return t[:, :, -1:].expand_as(t).flatten(1, 3)


def hop(model, maps, a, x, prop, steps):
    """One step from frame a to frame x (|x - a| <= HOP; index tensors into the prop / steps tables)."""
    actions, dt = path(steps, a, x)
    with torch.autocast("cuda", torch.bfloat16):
        return model(maps, actions[:, :HOP], dt, prop[a], prop[x]).float()


@torch.no_grad()
def chain(model, maps, a, b, prop, steps, last=False):
    """Hops of at most HOP frames from frame a toward frame b, each from the previous hop's output. last: stop before the
    final hop (the generator trains that one from its own chain). Returns the maps and the frame reached."""
    return chain_grad(model, maps, a, b, prop, steps, last)


def chain_grad(model, maps, a, b, prop, steps, last=False):
    maps, cur = maps.clone(), a.clone()
    while True:
        rem = b - cur
        i = torch.nonzero(rem.abs() > HOP if last else rem != 0).squeeze(1)
        if len(i) == 0:
            return maps, cur
        nxt = cur[i] + rem[i].clamp(-HOP, HOP)
        maps[i] = hop(model, maps[i], cur[i], nxt, prop, steps)
        cur[i] = nxt


def track_scale(algo, target):
    # the last batch of an epoch can hold one sample (Spatial task 5: 5249 = 164 x 32 + 1), whose variance is NaN
    if len(target) < 2:
        return
    v = target.detach().var(0).mean()
    algo.patch_var = v if algo.patch_var is None else 0.99 * algo.patch_var + 0.01 * v


def pair_loss(algo, maps, a, b, prop, steps, target, emb, note=False):
    start, cur = chain(algo.patch, maps, a, b, prop, steps, last=True)
    pred = pool(hop(algo.patch, start, cur, b, prop, steps), emb)
    if note:
        note_residuals(algo, target - pred)
    return (pred - target).square().mean() / algo.patch_var


def self_replay_loss(algo, n):
    i = torch.randint(len(algo.patch_sr_y), (n,), device=algo.patch_sr_y.device)
    m = algo.patch_sr_members[i]
    a, x = algo.seed_g[algo.lat_seed[m]], algo.old_base[algo.lat_task[m]] + algo.lat_sample[m]
    out = hop(algo.patch, algo.patch_sr_maps[algo.lat_seed[m]].float(), a, x, algo.old_prop, algo.old_steps)
    return (pool(out, algo.patch_sr_emb) - algo.patch_sr_y[i].float()).square().mean() / algo.patch_var


MOVING = ("static", "dynamic", "mixed", "mapped")


def replay_offset(kind, teacher, start, maps, emb_start, emb, a, x, prop, steps, cameras, to_now=None):
    """Offset latent(x) - latent(a) that the generator of the task's start (teacher) gives for a member x of the seed a, as
    a target in the encoder of now. start / maps: the seed's map tokens at the start of the task / now. static: the offset
    of the start as it is. dynamic: the teacher's offset on the maps of now. mixed: static's direction with dynamic's size,
    per camera (as lifelong.world_continuous=mixed). mapped: static's offset through to_now, the map of latent
    differences fitted on the raw seeds, which exist in both encoders (seed_drift_er.fit_seed_map)."""
    if kind != "dynamic":
        fixed = pool(hop(teacher, start, a, x, prop, steps), emb_start) - pool(start, emb_start)
        if kind == "static":
            return fixed
        if kind == "mapped":
            return to_now(fixed)
    moved = pool(hop(teacher, maps, a, x, prop, steps), emb) - pool(maps, emb)
    if kind == "dynamic":
        return moved
    fixed, moved = fixed.unflatten(1, (cameras, -1)), moved.unflatten(1, (cameras, -1))
    return (fixed / fixed.norm(dim=2, keepdim=True).clamp(min=1e-6) * moved.norm(dim=2, keepdim=True)).flatten(1)


@torch.no_grad()
def fit_maps_from_start(algo):
    """patch_self_replay=mapped: per old task the map of latent differences from the encoder of the task's start to now."""
    from libero.lifelong.algos.seed_drift_er import fit_seed_map
    r, training = algo._image_dim(), algo.policy.training
    algo.policy.eval()
    now = torch.cat([algo.policy.encode_latents(batch)[0][:, :r].float() for batch in algo.seed_batches])
    algo.policy.train(training)
    start = pool(algo.patch_sr_maps.float(), algo.patch_sr_emb)
    algo.offset_maps = [fit_seed_map(start[algo.seed_task == j], now[algo.seed_task == j],
                                     algo.cfg.lifelong.get("offset_map_ridge", 0.1)) for j in range(len(algo.store))]


def moving_self_replay_loss(algo, seeds, maps, emb):
    """lifelong.patch_self_replay other than start: one member within a hop per raw seed of this step, from the seed's maps
    of this step (encoder of now), with the target replay_offset. The generator then rehearses the old tasks' members
    under the encoder as it drifts, not only the raw seed pairs."""
    lc = algo.cfg.lifelong
    if lc.patch_self_replay == "mapped" and (algo.n_steps == 1 or algo.n_steps % lc.refit_every == 0):
        fit_maps_from_start(algo)
    first, count = algo.patch_sr_first[seeds], algo.patch_sr_count[seeds]
    ok = count > 0
    if not ok.any():
        return maps.sum() * 0.
    maps, seeds, first, count = maps[ok], seeds[ok], first[ok], count[ok]
    m = algo.patch_sr_members[first + (torch.rand(len(count), device=count.device) * count).long()]
    a, x = algo.seed_g[seeds], algo.old_base[algo.lat_task[m]] + algo.lat_sample[m]
    with torch.no_grad():
        offset = replay_offset(lc.patch_self_replay, algo.patch_teacher, algo.patch_sr_maps[seeds].float(), maps,
                               algo.patch_sr_emb, emb, a, x, algo.old_prop, algo.old_steps,
                               len(algo.policy.dp.obs_encoder.rgb_keys), lambda d: algo._map_offsets(d, algo.lat_task[m]))
        target = pool(maps, emb) + offset
    pred = pool(hop(algo.patch, maps, a, x, algo.old_prop, algo.old_steps), emb)
    return (pred - target).square().mean() / algo.patch_var


def step(model, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()


def get_model(algo):
    if algo.patch is None:
        lc, enc = algo.cfg.lifelong, algo.policy.dp.obs_encoder
        positions, channels = enc.spatial_embedding.shape
        n = len(enc.rgb_keys) * algo.policy.n_obs_steps * positions
        if lc.get("patch_head", "transformer") == "mlp":  # runs from before patch_head have the transformer
            model = PatchMLP(n, channels, algo._prop_dim(), lc.patch_mlp_code, lc.patch_mlp_width)
            shape = f"MLP width {lc.patch_mlp_width}, token code {lc.patch_mlp_code}"
        else:
            model = PatchPredictor(n, channels, algo._prop_dim(), lc.patch_width, lc.patch_depth)
            shape = f"transformer width {lc.patch_width}, depth {lc.patch_depth}"
        keep = lc.get("patch_keep_positions", 0)
        model.gate = (keep, algo.policy.n_obs_steps, positions)
        if keep:
            shape += f", residual on {keep} of {positions} agentview positions per frame"
        algo.patch = model.to(algo.cfg.device)
        print(f"[patch] generator: {n} map tokens of {channels} channels, {shape}, "
              f"{sum(p.numel() for p in algo.patch.parameters()) / 1e6:.2f} M parameters")
    return algo.patch


@torch.no_grad()
def encode(algo, dataset, num_workers):
    """Map tokens (fp16), latents and step actions of every frame through the encoder of now (eval, center crop)."""
    enc = algo.policy.dp.obs_encoder
    training = algo.policy.training
    algo.policy.eval()
    maps, conds, steps = [], [], []
    for data in DataLoader(dataset, batch_size=128, shuffle=False, num_workers=num_workers):
        with capture(enc) as raw:
            cond, act = algo.policy.encode_latents(algo.map_tensor_to_device(data))
        maps.append(tokens(enc, raw, len(cond)).half())
        conds.append(cond.float())
        steps.append(act[:, 0].float())
    algo.policy.train(training)
    return torch.cat(maps), torch.cat(conds), torch.cat(steps)


def with_partners(algo, dataset):
    """learn_one_task: proprio and step action of every frame of the task (the chains' intermediate frames) and a
    partner frame of the same demo for every sample."""
    from libero.lifelong.algos.seed_drift_er import WithPartner, step_actions
    r, p = algo._image_dim(), algo._prop_dim()
    algo.patch_cur_prop = algo._encode(dataset)[0][:, r:r + p]
    algo.patch_cur_steps = step_actions(dataset).to(algo.cfg.device)
    return WithPartner(dataset, algo.cfg.lifelong.patch_max_dt, signed=True)


def begin(algo):
    """Start of every task: the generator (first task) and its optimizer for the updates during the task."""
    lc = algo.cfg.lifelong
    assert lc.seed_selection in ("paired", "staggered_pairs") and lc.seed_assign is None
    assert lc.near_seed_reach is None and lc.latent_fraction == 1. and not lc.latent_pred_weight
    get_model(algo)
    algo.patch_opt = torch.optim.AdamW(algo.patch.parameters(), lr=lc.patch_lr, fused=True)
    algo.patch_sr_y = algo.patch_teacher = None
    algo.patch_losses = []
    kind = lc.get("patch_self_replay", "start")
    assert kind == "start" or (kind in MOVING and not lc.patch_end_steps), f"patch_self_replay={kind}, end-of-task fit {lc.patch_end_steps}"


@torch.no_grad()
def setup(algo):
    """Start of a task with old tasks: the seeds' maps through the encoder of now (eval) and self-replay targets of the
    generator as it is now for every member within one hop of its seed (as AR-32's latent_pred_self_replay)."""
    algo._setup_ar_tables()
    if near_grad(algo):
        setup_near(algo)
    enc = algo.policy.dp.obs_encoder
    training = algo.policy.training
    algo.policy.eval()
    parts, latents = [], []
    for batch in algo.seed_batches:
        with capture(enc) as raw:
            z = algo.policy.encode_latents(batch)[0]
        parts.append(tokens(enc, raw, len(z)).half())
        latents.append(z[:, :algo._image_dim()].half())
    algo.policy.train(training)
    if algo.cfg.lifelong.get("patch_replay_seed_diff", 0.0):
        algo.patch_seed_latents = torch.cat(latents)
        count = torch.tensor([len(e["seeds"]) for e in algo.store], device=algo.cfg.device)
        algo.patch_seed_range = (torch.cumsum(count, 0) - count, count)  # the seeds of old task j: first index, number
        assert count.sum() == len(algo.patch_seed_latents), (count, len(algo.patch_seed_latents))
    algo.patch_sr_maps, algo.patch_sr_emb = torch.cat(parts), enc.spatial_embedding.detach().clone()
    a, x = algo.seed_g[algo.lat_seed], algo.old_base[algo.lat_task] + algo.lat_sample
    algo.patch_sr_members = torch.nonzero((x - a).abs() <= HOP).squeeze(1)
    kind = algo.cfg.lifelong.get("patch_self_replay", "start")
    if kind != "start":  # no cached targets: the generator of now, frozen, gives them per step (moving_self_replay_loss)
        algo.patch_teacher = deepcopy(algo.patch).eval().requires_grad_(False)
        seed = algo.lat_seed[algo.patch_sr_members]
        algo.patch_sr_members = algo.patch_sr_members[torch.argsort(seed, stable=True)]
        algo.patch_sr_count = torch.bincount(seed, minlength=len(algo.patch_sr_maps))
        algo.patch_sr_first = torch.cumsum(algo.patch_sr_count, 0) - algo.patch_sr_count
        size = sum(p.numel() * p.element_size() for p in algo.patch_teacher.parameters())
        algo.replay_cost["patch_teacher_bytes_during_task"] = int(size)
        print(f"[patch] task {algo.current_task}: {kind} self-replay on the maps of every step, {len(seed)} of {len(a)} "
              f"members within {HOP} frames of their seed, {len(algo.patch_sr_maps)} seeds, frozen generator of the "
              f"task's start {size / 1e6:.1f} MB (in memory during the task only)")
        return
    ys = []
    for m in algo.patch_sr_members.split(1024):
        out = hop(algo.patch, algo.patch_sr_maps[algo.lat_seed[m]].float(), a[m], x[m], algo.old_prop, algo.old_steps)
        ys.append(pool(out, algo.patch_sr_emb).half())
    algo.patch_sr_y = torch.cat(ys)
    print(f"[patch] task {algo.current_task}: {len(algo.patch_sr_y)} of {len(a)} members within {HOP} frames of their "
          f"seed as self-replay targets, {len(algo.patch_sr_maps)} seeds")


def replay(algo, maps, mem, emb):
    """Latents of the members mem, chained from their seeds' maps of this step."""
    a, x = algo.seed_g[algo.lat_seed[mem]], algo.old_base[algo.lat_task[mem]] + algo.lat_sample[mem]
    return pool(chain(algo.patch, maps, a, x, algo.old_prop, algo.old_steps)[0], emb)


def frozen_generator(algo):
    """The generator of now as a fixed function: gradients reach its input, not its weights. The weights are copies, because
    the generator's own step (update) changes them before the policy loss is propagated back."""
    weights = {k: v.detach().clone() for k, v in algo.patch.state_dict(keep_vars=True).items()}
    return lambda *args: functional_call(algo.patch, weights, args)


def near_grad(algo):
    lc = algo.cfg.lifelong
    return lc.member_encoder_grad and lc.get("patch_member_grad", "through") == "near"


def raw_seeds(algo, index):
    """The raw seeds at these positions of algo.seed_batches (all batches but the last have the first one's size)."""
    def take(d, i):
        return {k: take(v, i) if isinstance(v, dict) else v[i] for k, v in d.items() if torch.is_tensor(v) or isinstance(v, dict)}

    def join(parts):  # er.merge_datas joins tensors on the CPU only
        return {k: join([d[k] for d in parts]) if isinstance(v, dict) else torch.cat([d[k] for d in parts]) for k, v in parts[0].items()}
    packed = algo.seed_batches.packed
    size = len(packed[0]["actions"])
    batch = index // size
    found = join([take(packed[b], index[batch == b] % size) for b in batch.unique().tolist()])
    return algo.seed_batches.unpack(take(found, torch.argsort(torch.argsort(batch, stable=True))))


@torch.no_grad()
def setup_near(algo):
    """patch_member_grad=near, start of a task: for every raw seed the members whose nearest seed of the task it is (latents of the
    task's own encoder, as the old-space runs assign their members; one index per member to store)."""
    r, near, base = algo._image_dim(), [], 0
    for e in algo.store:
        seeds, x = e["cond"][e["seeds"], :r].float(), torch.nonzero(algo._nonseed(e)).squeeze(1)
        near.append(torch.cat([torch.cdist(e["cond"][i, :r].float(), seeds).argmin(1) for i in x.split(2048)]) + base)
        base += len(seeds)
    near = torch.cat(near)
    assert len(near) == len(algo.lat_seed)
    algo.near_seed = near
    algo.near_order = torch.argsort(near, stable=True)
    algo.near_count = torch.bincount(near, minlength=base)
    algo.near_start = torch.cumsum(algo.near_count, 0) - algo.near_count
    algo.near_maps = None
    own = (near == algo.lat_seed).float().mean().item()
    print(f"[patch] task {algo.current_task}: encoder gradient of {len(near)} members through their nearest raw seed ({own:.2f} of them their own demo's)")


@torch.no_grad()
def refresh_near_maps(algo):
    """All raw seeds' maps through the encoder of now (random crops, as in training), every refit_every steps: a member's own
    seed, from which the generator starts, is usually not among the step's seeds."""
    enc, parts = algo.policy.dp.obs_encoder, []
    for batch in algo.seed_batches:
        with capture(enc) as raw:
            z = algo.policy.encode_latents(batch)[0]
        parts.append(tokens(enc, raw, len(z)).half())
    algo.near_maps = torch.cat(parts)


def replay_with_grad(algo, maps, seed_latents, mem, emb):
    """lifelong.member_encoder_grad=true: replay()'s latents, through which the policy loss also trains the encoder on the
    seeds' images, as in the old-space runs, where this keeps the replay valid under the moving encoder (ss10_shared 0.838,
    without it 0.602; experiments/2026-12-22_generator_postmortem, takeaway 50). lifelong.patch_member_grad: through = back
    through the generator into the seed's maps | seed = as if the member were the seed's latent + a fixed offset
    (the old-space runs' rule) | near = the same rule, but the seed is the member's nearest one of any demo (seed_latents), while
    the generator still starts from the member's own seed."""
    kind = algo.cfg.lifelong.get("patch_member_grad", "through")
    if kind == "near":
        z = replay(algo, algo.near_maps[algo.lat_seed[mem]].float(), mem, emb.detach())
        return seed_latents + (z - seed_latents).detach()
    if kind == "seed":
        z = replay(algo, maps.detach(), mem, emb.detach())
        return seed_latents + (z - seed_latents).detach()
    assert kind == "through", kind
    a, x = algo.seed_g[algo.lat_seed[mem]], algo.old_base[algo.lat_task[mem]] + algo.lat_sample[mem]
    return pool(chain_grad(frozen_generator(algo), maps, a, x, algo.old_prop, algo.old_steps)[0], emb)


RESIDUALS = 4096


def note_residuals(algo, residual):
    """The generator's errors on the raw seed pairs of the last steps (newest RESIDUALS of them, in memory only)."""
    residual = residual.detach().half()
    if algo.patch_residuals is None:
        algo.patch_residuals, algo.patch_residual_count = residual.new_zeros(RESIDUALS, residual.shape[1]), 0
    i = (algo.patch_residual_count + torch.arange(len(residual), device=residual.device)) % RESIDUALS
    algo.patch_residuals[i] = residual
    algo.patch_residual_count += len(residual)


@torch.no_grad()
def vary(algo, z, seed_latents, tasks=None):
    """lifelong.patch_replay_seed_diff / patch_replay_noise / patch_replay_residual: the variation a regression averages
    away, put back onto the replayed latents z (of old tasks `tasks`). seed_diff: that multiple of the difference between
    two random raw seeds' latents of the same task, so along directions in which real frames of the task differ. noise:
    normal noise of that share of every dimension's spread over the raw seeds (running mean over the steps). residual:
    that multiple of the error the generator made on a random recent raw seed pair. Without it the policy fits the generated points as well as the oracle fits real latents, but not the real latents around
    them (experiments/2026-12-22_generator_postmortem, variation_arms.py)."""
    lc = algo.cfg.lifelong
    noise, residual = lc.get("patch_replay_noise", 0.0), lc.get("patch_replay_residual", 0.0)
    seed_diff = lc.get("patch_replay_seed_diff", 0.0)
    if seed_diff:
        first, count = algo.patch_seed_range[0][tasks], algo.patch_seed_range[1][tasks]
        a, b = [first + (torch.rand(len(z), generator=algo.lat_gen, device=z.device) * count).long() for _ in range(2)]
        z = z + seed_diff * (algo.patch_seed_latents[a] - algo.patch_seed_latents[b]).float()
    if noise:
        var = seed_latents.detach().float().var(0)
        algo.patch_dim_var = var if algo.patch_dim_var is None else 0.99 * algo.patch_dim_var + 0.01 * var
        z = z + noise * algo.patch_dim_var.sqrt() * torch.randn(z.shape, generator=algo.lat_gen, device=z.device)
    if residual and algo.patch_residuals is not None:
        n = min(algo.patch_residual_count, RESIDUALS)
        z = z + residual * algo.patch_residuals[torch.randint(n, (len(z),), generator=algo.lat_gen, device=z.device)].float()
    return z


@torch.no_grad()
def current_generated(algo, data, batch, cond, partner, n_cur, emb):
    """lifelong.patch_current_generated: a share of the current samples once more as generated latents, chained from
    their partner frame's maps (encoder of now, train mode, as the old tasks' seeds) to the sample, with the sample's
    proprio, instruction and actions. Being generated then no longer marks a sample as an old task's, so the policy
    cannot tell tasks with the same scene apart by it (experiments/09_cross_run_diagnosis/2026-12-20_input_reliance: ss10p_patch_mlp took task
    9's bowl on real task-7 starts but not on generated ones). Returns (rows of global_cond, actions) or None."""
    k = int(round(algo.cfg.lifelong.get("patch_current_generated", 0.0) * n_cur))
    sel = torch.nonzero(partner["dt"] != 0).squeeze(1)[:k]
    if len(sel) == 0:
        return None
    p, r = algo.policy, algo._image_dim()
    enc = p.dp.obs_encoder
    obs = {key: partner["obs"][key][sel] for key in p.rgb_keys + p.low_dim_keys}
    u = p._dp_batch({"obs": obs, "task_emb": data["task_emb"][:n_cur][sel],
                     "actions": data["actions"][:n_cur][sel]})["obs"]
    with capture(enc) as raw:
        z = enc(p.dp.normalizer.normalize(u))
    maps = tokens(enc, raw, len(z)).float()
    x = partner["index"][sel]
    generated = pool(chain(algo.patch, maps, x + partner["dt"][sel], x, algo.patch_cur_prop, algo.patch_cur_steps)[0],
                     emb)
    if algo.n_steps == 1:
        print(f"[patch] task {algo.current_task}: {len(sel)} of {n_cur} current samples per step also as generated "
              f"latents (from a partner up to {algo.cfg.lifelong.patch_max_dt} frames away)", flush=True)
    return torch.cat([generated, cond[:n_cur][sel, r:]], 1), batch["action"][:n_cur][sel]


def observe(algo, data):
    """One policy step on the current batch, the raw seeds and one replayed member per seed, then one generator step."""
    partner = algo.map_tensor_to_device(data.pop("partner"))
    algo.n_steps += 1
    p, dev, r = algo.policy, algo.cfg.device, algo._image_dim()
    n_cur = len(data["actions"])
    seeds = None
    if algo.seed_loader is not None:
        buf = next(algo.seed_loader)
        seeds = (buf.pop("seed_index").to(dev), buf.pop("neighbor_index").to(dev),
                 algo.map_tensor_to_device(buf.pop("neighbor_obs")))
        data = merge_datas(data, buf)
    data = algo.map_tensor_to_device(data)
    algo.optimizer.zero_grad()
    batch = p._dp_batch(data)
    enc = p.dp.obs_encoder
    with capture(enc) as raw:
        cond = enc(p.dp.normalizer.normalize(batch["obs"]))
    maps_grad = tokens(enc, raw, len(cond)).float()
    maps = newest_step(algo, maps_grad.detach())
    if seeds is not None and algo.seed_step_diff is not None:
        cond = cond + F.pad(algo.seed_step_diff[seeds[0]].float(), (0, cond.shape[1] - r, n_cur, 0))
    emb = enc.spatial_embedding.detach()
    global_cond, actions = cond, batch["action"]
    if seeds is not None:
        near = near_grad(algo)
        if near and (algo.near_maps is None or algo.n_steps % algo.cfg.lifelong.refit_every == 0):
            refresh_near_maps(algo)
        order, starts, counts = ((algo.near_order, algo.near_start, algo.near_count) if near else
                                 (algo.member_order, algo.seed_start, algo.seed_count))
        count = counts[seeds[0]]
        valid = count > 0
        pick = (torch.rand(len(count), generator=algo.lat_gen, device=dev) * count.clamp(min=1)).long()
        mem = order[(starts[seeds[0]] + pick)[valid]]
        P = algo._prop_dim()
        low = torch.cat([algo.lat_low[mem][:, :P], cond[n_cur:, r + P:][valid]], 1)
        if algo.patch_seed_latents is not None:  # the seeds of this step through the encoder of now, the others a few steps old
            algo.patch_seed_latents[seeds[0]] = cond[n_cur:, :r].detach().half()
        if algo.cfg.lifelong.member_encoder_grad:
            assert not any(algo.cfg.lifelong.get(k, 0.0) for k in ("patch_replay_seed_diff", "patch_replay_noise", "patch_replay_residual"))
            member_latents = replay_with_grad(algo, maps_grad[n_cur:][valid], cond[n_cur:, :r][valid], mem, enc.spatial_embedding)
        else:
            member_latents = vary(algo, replay(algo, maps[n_cur:][valid], mem, emb), cond[n_cur:, :r], algo.lat_task[mem])
        global_cond = torch.cat([cond, torch.cat([member_latents, low], 1)])
        actions = torch.cat([actions, algo.lat_actions[mem]])
    extra = current_generated(algo, data, batch, cond, partner, n_cur, emb)
    if extra is not None:
        global_cond = torch.cat([global_cond, extra[0]])
        actions = torch.cat([actions, extra[1]])
    loss = p.dp.compute_loss_from_global_cond(global_cond, p.dp.normalizer["action"].normalize(actions))
    update(algo, data, maps, n_cur, partner, seeds, emb)
    return algo._optimizer_step(loss, loss)


def update(algo, data, maps, n_cur, partner, seeds, emb):
    """One generator step: current-task pairs, raw seed pairs of the old tasks (both chained, the last hop trained) and
    self-replay targets, equal weights. Targets: the partners through the encoder of now (train mode), no gradient."""
    p, r = algo.policy, algo._image_dim()
    groups = [partner["obs"]] + ([seeds[2]] if seeds is not None else [])
    obs = {k: torch.cat([g[k] for g in groups]) for k in p.rgb_keys + p.low_dim_keys}
    with torch.no_grad():
        u = p._dp_batch({"obs": obs, "task_emb": data["task_emb"], "actions": data["actions"]})["obs"]
        target = p.dp.obs_encoder(p.dp.normalizer.normalize(u))[:, :r].float()
        if seeds is not None and algo.seed_step_diff is not None:
            target[n_cur:] += algo.seed_step_diff[seeds[1]].float()
    a = partner["index"]
    b = a + partner["dt"]
    ok = b != a
    track_scale(algo, target[:n_cur][ok])
    terms = [pair_loss(algo, maps[:n_cur][ok], a[ok], b[ok], algo.patch_cur_prop, algo.patch_cur_steps,
                       target[:n_cur][ok], emb)]
    if seeds is not None:
        a, b = algo.seed_g[seeds[0]], algo.seed_g[seeds[1]]
        ok = a != b
        # staggered_pairs: few demos hold a second seed, so a step may draw no pair at all
        terms.append(pair_loss(algo, maps[n_cur:][ok], a[ok], b[ok], algo.old_prop, algo.old_steps,
                               target[n_cur:][ok], emb, note=bool(algo.cfg.lifelong.get("patch_replay_residual", 0.0)))
                     if ok.any() else maps.sum() * 0.)
        terms.append(self_replay_loss(algo, len(a)) if algo.patch_teacher is None else
                     moving_self_replay_loss(algo, seeds[0], maps[n_cur:], emb))
    step(algo.patch, algo.patch_opt, sum(terms) / len(terms))
    algo.patch_losses.append(torch.stack([t.detach() for t in terms]))
    if algo.n_steps % 1000 == 0:
        mean = torch.stack(algo.patch_losses).mean(0).tolist()
        algo.patch_losses = []
        if not all(map(math.isfinite, mean)):
            raise ValueError(f"non-finite patch generator loss in task {algo.current_task}: {mean}")
        names = ["current", "seed pairs", "self-replay"]
        print(f"[patch] task {algo.current_task} step {algo.n_steps}: " +
              ", ".join(f"{name} {v:.4f}" for name, v in zip(names, mean)), flush=True)


def finish(algo, task_id, dataset):
    """End of a task: the end-of-task fit (lifelong.patch_end_steps > 0; 0: the generator learns only during the task),
    then the generator is saved per task (a resumed run reloads it) and validated."""
    model = get_model(algo)
    file = Path(algo.experiment_dir) / "seed_drift" / f"patch_task{task_id}.pt"
    if file.exists():
        model.load_state_dict(torch.load(file, map_location=algo.cfg.device, weights_only=True))
        print(f"[patch] restored {file}")
        return
    algo._setup_ar_tables()
    if algo.cfg.lifelong.patch_end_steps:
        fit(algo, task_id, dataset)
    file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), file.with_suffix(".tmp"))
    file.with_suffix(".tmp").replace(file)
    validate(algo, task_id)


def fit(algo, task_id, dataset):
    """The generator's fit on all frames of the finished task (maps and latents of the encoder of now), half of every
    step on the self-replay targets of the old tasks, as AR-32's end-of-task training."""
    from libero.lifelong.algos.seed_drift_er import demo_and_time
    lc, dev = algo.cfg.lifelong, algo.cfg.device
    model = algo.patch
    if task_id:
        validate(algo, task_id, "adapted")
    pairs = None
    if task_id and lc.patch_end_old == "now":
        setup(algo)
        pairs = seed_pairs(algo)
    maps, cond, _ = encode(algo, dataset, algo.cfg.train.num_workers)
    y = cond[:, :algo._image_dim()]
    emb = algo.policy.dp.obs_encoder.spatial_embedding.detach()
    demo, t = [v.to(dev) for v in demo_and_time(dataset)]
    lo = -t.clamp(max=lc.patch_max_dt)
    hi = (torch.bincount(demo)[demo] - 1 - t).clamp(max=lc.patch_max_dt)
    frames = torch.nonzero(hi > lo).squeeze(1)
    base = algo.old_base[task_id]
    steps = lc.patch_end_steps
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-5)
    g = torch.Generator(device=dev).manual_seed(algo.cfg.seed * 1000 + task_id)
    old = algo.patch_sr_y is not None
    print(f"[patch] task {task_id} end-of-task fit: {len(frames)} frames, self-replay "
          f"{len(algo.patch_sr_y) if old else 0} targets, {steps} steps")
    total = 0.
    for i in range(steps):
        s = frames[torch.randint(len(frames), (256,), device=dev, generator=g)]
        k = lo[s] + (torch.rand(len(s), device=dev, generator=g) * (hi[s] - lo[s])).long()
        x = s + k + (k >= 0).long()
        track_scale(algo, y[x])
        loss = pair_loss(algo, maps[s].float(), base + s, base + x, algo.old_prop, algo.old_steps, y[x], emb)
        if pairs is not None:
            k = torch.randint(len(pairs[0]), (128,), device=dev, generator=g)
            a, b = pairs[0][k], pairs[1][k]
            seed_loss = pair_loss(algo, algo.patch_sr_maps[a].float(), algo.seed_g[a], algo.seed_g[b], algo.old_prop,
                                  algo.old_steps, pool(algo.patch_sr_maps[b].float(), emb), emb)
            loss = 0.5 * loss + 0.25 * self_replay_loss(algo, 256) + 0.25 * seed_loss
        elif old:
            loss = 0.5 * (loss + self_replay_loss(algo, 256))
        step(model, opt, loss)
        schedule.step()
        total += loss.item()
        if (i + 1) % 2000 == 0:
            print(f"[patch] task {task_id} end-of-task fit step {i + 1}/{steps}: loss {total / 2000:.4f}", flush=True)
            total = 0.
            if not torch.isfinite(loss):
                raise ValueError("non-finite patch generator loss")


def seed_pairs(algo):
    """Every ordered pair of old-task seeds of the same demo, as indices into the old tasks' seeds (the finished task's
    seeds come last in the store and are left out)."""
    partners = algo._seed_partners()[:len(algo.patch_sr_maps)]
    a = [i for i, p in enumerate(partners) for _ in p]
    b = [j for p in partners for j in p]
    dev = algo.cfg.device
    return torch.tensor(a, device=dev), torch.tensor(b, device=dev)


@torch.no_grad()
def validate(algo, stage, label="final"):
    """Report only, on the held-out demos of every task so far: paired seeds as in training, every member chained from
    its seed through the encoder of now; mean squared error of the replayed latent and of the seed's own latent to the
    true one, in units of the true latents' per-dimension variance."""
    from libero.lifelong.algos.seed_drift_er import demo_and_time, paired_seeds
    r, p, dev = algo._image_dim(), algo._prop_dim(), algo.cfg.device
    emb = algo.policy.dp.obs_encoder.spatial_embedding.detach()
    for j, ds in enumerate(algo.val_datasets[:stage + 1]):
        if ds is None:
            continue
        demo, t = demo_and_time(ds)
        seeds, assign = paired_seeds(demo, t, max(2, (len(ds) + 99) // 100))
        x = ((assign >= 0) & ~torch.isin(torch.arange(len(ds)), seeds)).nonzero().flatten()
        a = seeds[assign[x]]
        maps, cond, steps = encode(algo, ds, 0)
        a, x = a.to(dev), x.to(dev)
        out = torch.cat([chain(algo.patch, newest_step(algo, maps[aa].float()), aa, xx, cond[:, r:r + p], steps)[0]
                         for aa, xx in zip(a.split(256), x.split(256))])
        y, seed = cond[x, :r], cond[a, :r]
        var = y.var(0, unbiased=False).mean()
        far = (x - a).abs() > HOP
        pred = (pool(out, emb) - y).square().mean(1) / var
        copy = (seed - y).square().mean(1) / var
        print(f"[patch-val] stage={stage} task={j} model={label} n={len(x)} copy={copy.mean().item():.4f} "
              f"pred={pred.mean().item():.4f} pred_one_hop={pred[~far].mean().item():.4f} "
              f"pred_chained={pred[far].mean().item() if far.any() else float('nan'):.4f}")
