"""Single-seed replay. Only raw seeds, action paths and proprioception cross task boundaries."""
from pathlib import Path
from copy import deepcopy
import torch
from .latent_world import P, World, path
from .world_alignment import refresh


def inputs(algo, seed, a, x):
    actions, dt = path(algo.old_steps, a, x)
    return seed, actions, dt, algo.old_prop[x]


def update(model, optimizer, batch, target):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', torch.bfloat16):
        loss = model.loss(*batch, target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    model.eval()
    return loss.detach()


@torch.no_grad()
def generate(model, batch):
    model.eval()
    with torch.autocast('cuda', torch.bfloat16):
        return model.generate(*batch)


def setup(algo):
    lc = algo.cfg.lifelong
    assert lc.seed_selection == 'paired' and lc.seed_per_demo == 2 and not lc.member_encoder_grad
    assert lc.seed_assign is None and lc.near_seed_reach is None and lc.latent_fraction == 1.
    assert not lc.latent_pred_weight and algo._prop_dim() == 18
    algo._setup_ar_tables()
    algo.world_source = algo.world_readout = None
    if not lc.get('world_align_every', 0):
        algo.world_opt = torch.optim.AdamW(algo.world.parameters(), lr=lc.world_adapt_lr, fused=True)
    for e in algo.store:
        x = algo._nonseed(e).nonzero().flatten()
        assert (x-e["seeds"][e["assign"][x]]).abs().max() <= P, "member outside supported path"


def replay(algo, z, mem):
    a = algo.seed_g[algo.lat_seed[mem]]
    x = algo.old_base[algo.lat_task[mem]] + algo.lat_sample[mem]
    source = z if algo.world_source is None else algo.world_source[algo.lat_seed[mem]]
    pred = generate(algo.world, inputs(algo, source, a, x))
    if algo.world_readout is not None:
        pred = algo.world_readout(pred, algo.lat_task[mem])
    return pred - z


def adapt(algo):
    """Periodic updates from fresh raw seeds only. Each other endpoint is exclusively a label."""
    interval = algo.cfg.lifelong.get('world_align_every', 0)
    if interval:
        # Keep the predictor and its seed coordinates unchanged during policy optimization.
        if algo.n_steps == 1 or algo.n_steps % interval == 0:
            refresh(algo)
        return
    if not algo.cfg.lifelong.world_adapt_every or algo.n_steps % algo.cfg.lifelong.world_adapt_every:
        return
    b = torch.randint(len(algo.seed_batches), (1,), generator=None).item()
    was_training = algo.policy.training
    algo.policy.eval()
    with torch.no_grad():
        z = algo.policy.encode_latents(algo.seed_batches[b])[0][:, :algo._image_dim()]
    algo.policy.train(was_training)
    # Seed batches start at even indices and have an even size. Paired seeds are consecutive.
    a = algo.seed_g[b*128:b*128+len(z)]
    other = torch.arange(len(z), device=z.device) ^ 1
    ok = (a-a[other]).abs() <= P
    if ok.any():
        update(algo.world, algo.world_opt, inputs(algo, z[ok], a[ok], a[other[ok]]), z[other[ok]])


@torch.no_grad()
def old_examples(algo):
    """Refresh every old anchor and draw pseudo-targets once. No old member image or label."""
    r = algo._image_dim()
    seeds = torch.cat([algo.policy.encode_latents(b)[0][:, :r] for b in algo.seed_batches])
    a = algo.seed_g[:len(seeds)]
    other = torch.arange(len(a), device=a.device) ^ 1
    ok = (a-a[other]).abs() <= P
    examples = [(seeds[ok], a[ok], a[other[ok]], seeds[other[ok]])]
    if algo.cfg.lifelong.world_self:
        z = seeds[algo.lat_seed]
        start = a[algo.lat_seed]
        x = algo.old_base[algo.lat_task] + algo.lat_sample
        source = z if algo.world_source is None else algo.world_source[algo.lat_seed]
        pred = torch.cat([generate(algo.world, inputs(algo, zs, aa, xx))
                          for zs, aa, xx in zip(source.split(256), start.split(256), x.split(256))])
        if algo.world_source is not None:
            refresh(algo, seeds)
            pred = algo.world_readout.ordered(pred, algo.lat_task)
        examples.append((z, start, x, pred))
    return examples


def finish(algo, task_id, dataset, demo_and_time):
    """Fit after the policy update. The encoder is fixed throughout this phase."""
    lc = algo.cfg.lifelong
    if algo.cfg.get("pretrain_n_tasks", 0):
        raise ValueError("world_grad currently supports sequential policy training only")
    device = algo.cfg.device
    r = algo._image_dim()
    if task_id == 0:
        algo.world = World(r, kind=lc.world_kind).to(device).eval()
    file = Path(algo.experiment_dir)/'seed_drift'/f'world_task{task_id}.pt'
    if file.exists():
        algo.world.load_state_dict(torch.load(file, map_location=device, weights_only=True))
        print(f'[world] restored {file}')
        return
    algo._setup_ar_tables()
    training = algo.policy.training
    algo.policy.eval()
    previous = old_examples(algo) if task_id else []
    # Evaluation only. Neither reference provides training examples or gradients.
    refs = {}
    if task_id:
        if algo.world_source is None:
            refs['adapted'] = deepcopy(algo.world).eval()
        algo.world_source = algo.world_readout = None
        refs['frozen'] = deepcopy(algo.world).eval()
        last = file.with_name(f'world_task{task_id-1}.pt')
        refs['frozen'].load_state_dict(torch.load(last, map_location=device, weights_only=True))
    algo.policy.train(training)
    demo, t = demo_and_time(dataset)
    lo = (-t).clamp(min=-64).to(device)
    hi = (torch.bincount(demo)[demo]-1-t).clamp(max=64).to(device)
    z = algo.store[task_id]['cond'][:, :r]
    opt = torch.optim.AdamW(algo.world.parameters(), lr=3.5e-4, fused=True)
    steps = lc.world_steps
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3.5e-5)
    print(f'[world] task {task_id}, current {len(z)}, old supervision {[len(p[0]) for p in previous]}')
    for i in range(steps):
        n = 192 - 48*len(previous)
        a = torch.randint(len(z), (n,), device=device)
        dt = lo[a]+(torch.rand(n, device=device)*(hi[a]-lo[a])).long()
        x = a+dt+(dt >= 0).long()
        batch = [(z[a], a+algo.old_base[task_id], x+algo.old_base[task_id], z[x])]
        for example in previous:
            idx = torch.randint(len(example[0]), (48,), device=device)
            batch.append(tuple(v[idx] for v in example))
        seed, start, end, target = [torch.cat(v) for v in zip(*batch)]
        loss = update(algo.world, opt, inputs(algo, seed, start, end), target)
        schedule.step()
        if (i+1) % 500 == 0 or i == steps-1:
            print(f'[world] task {task_id} step {i+1}/{steps} loss {loss.item():.5f}')
            if not torch.isfinite(loss):
                raise ValueError('nonfinite world loss')
    torch.save(algo.world.state_dict(), file.with_suffix('.tmp'))
    file.with_suffix('.tmp').replace(file)
    validate(algo, task_id, demo_and_time, refs)


@torch.no_grad()
def validate(algo, stage, demo_and_time, refs):
    """Report only. Validation demos never provide updates or enter the buffer."""
    from .seed_drift_er import paired_seeds
    r = algo._image_dim()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(321)
        for j, ds in enumerate(algo.val_datasets[:stage+1]):
            if ds is None:
                continue
            demo, t = demo_and_time(ds)
            seeds, assign = paired_seeds(demo, t, max(2, (len(ds)+99)//100))
            x = ((assign >= 0) & ~torch.isin(torch.arange(len(ds)), seeds)).nonzero().flatten()
            a = seeds[assign[x]]
            keep = (x-a).abs() <= P
            if not keep.any():
                continue
            x, a = x[keep], a[keep]
            # The validation set has only five demos. Avoid spawning a separate pool for each.
            was_training = algo.policy.training
            algo.policy.eval()
            chunks = [algo.policy.encode_latents(algo.map_tensor_to_device(batch))
                      for batch in torch.utils.data.DataLoader(ds, batch_size=128, num_workers=0)]
            cond, act = [torch.cat(v).float() for v in zip(*chunks)]
            algo.policy.train(was_training)
            a, x = a.to(cond.device), x.to(cond.device)
            seed, y = cond[a, :r], cond[x, :r]
            batch = (seed, *path(act[:, 0], a, x), cond[x, r:r+18])
            # Common random numbers let each comparison use the same noise draws.
            state = torch.cuda.get_rng_state()
            draws = torch.stack([generate(algo.world, batch) for _ in range(4)])
            var = y.var(0, unbiased=False).mean().clamp(min=1e-8)
            copy_err = (seed-y).square().mean()/var
            mean_err = (draws.mean(0)-y).square().mean()/var
            sample_err = (draws-y).square().mean()/var
            print(f'[world-val] stage={stage} task={j} n={len(x)} copy={copy_err.item():.4f} '
                  f'mean4={mean_err.item():.4f} draw={sample_err.item():.4f}')

            for label, model in refs.items():
                torch.cuda.set_rng_state(state)
                pred = torch.stack([generate(model, batch) for _ in range(4)])
                err = (pred.mean(0)-y).square().mean()/var
                print(f'[world-ref] stage={stage} task={j} model={label} mean4={err.item():.4f}')
