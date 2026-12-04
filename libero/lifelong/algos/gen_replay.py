"""
GenReplay: seed replay plus generated latents, with one diffusion generator shared over all tasks.

At the end of task j, all of its samples x are encoded with the current encoder F_j (eval mode):
  - seed_fraction of them (k-means medoids of the image latents) are kept raw: the seeds s
  - every other sample x (a "member" of its nearest seed s(x)) keeps only small side information:
    its seed, action chunk and low-dim latent (proprio + task embedding, which do not drift)
  - the offsets d(x) = F_j(x) - F_j(s(x)) of the image latents are not stored. The generator
    learns them instead: a diffusion model (DDIM noise schedule, MLP denoiser)
    of d given F_j(s), proprio, action chunk and task embedding. One generator for all tasks,
    trained at the end of every task on the new task's offsets plus its own samples for the
    conditions of all older tasks (self-replay), the new task gen_new_task_share of every batch.

While training task t, every batch is the current-task batch + replay_ratio * batch_size raw
seeds of all past tasks (through the encoder F_t, with gradient) + one random member x per
replayed seed, with the latent F_t(s) + G(F_j(s), proprio(x), action(x), task) and the
action chunk of x. The seed latent F_t(s) carries the encoder gradient; the generated offset
is a constant.

Same method as SeedDriftER (branch seedDriftER) with drift_compensation=gen_grad, generator=cond,
gen_shared=true, except: diffusion instead of rectified flow, the offsets are generated in the
latent space itself (standardized per task and dimension) instead of per-task PCA bases, and the
generator is not conditioned on dt (the member's time distance to its seed).
"""
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler, Subset

from libero.lifelong.algos.base import Sequential
from libero.lifelong.algos.er import ER, merge_datas


# ---------------------------------------------------------------------- seeds
def kmeans_medoids(X, k, generator, iters=50, n_init=3):
    """k-means++ / Lloyd on the GPU; the sample nearest to each centroid (unique indices)."""
    best_inertia, best_C = math.inf, None
    n = X.shape[0]
    for _ in range(n_init):
        first = int(torch.randint(n, (1,), generator=generator))
        idx = [first]
        d2 = ((X - X[first]) ** 2).sum(1)
        for _ in range(1, k):
            i = int(torch.multinomial((d2 / d2.sum()).double().cpu(), 1, generator=generator))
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
    return torch.unique(torch.cdist(best_C, X).argmin(1))


class Indexed(Dataset):
    """A dataset whose samples also carry their index (seed_index)."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        data = self.dataset[i]
        data["seed_index"] = torch.tensor(i, dtype=torch.long)
        return data


class EndlessRandomSampler(Sampler):
    """Random permutations of range(n), one after another without end (the loader never restarts)."""

    def __init__(self, n, seed):
        self.n = n
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        while True:
            yield from torch.randperm(self.n, generator=self.generator).tolist()


# ---------------------------------------------------------------------- generator
def time_emb(t, dim=32):
    f = torch.exp(torch.linspace(0, math.log(1000), dim // 2, device=t.device))
    return torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], 1)


class ResMLP(nn.Module):
    def __init__(self, d_in, d_cond, d_out, width, blocks=4):
        super().__init__()
        self.inp = nn.Linear(d_in + d_cond, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            for _ in range(blocks)
        ])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d_out))

    def forward(self, x, c):
        h = self.inp(torch.cat([x, c], 1))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class OffsetDiffusion(nn.Module):
    """
    Diffusion model of standardized offsets y (B, R) given a condition c = [F_j(s) (R), rest]:
    the denoiser predicts prediction_type (epsilon: the noise, sample: y itself, v_prediction:
    the velocity) from (y_t, t, c); sampling with DDIM.
    """

    def __init__(self, R, d_cond_rest, width, n_train_timesteps=100, prediction_type="epsilon", d_seed=256):
        super().__init__()
        self.R = R
        self.seed_proj = nn.Linear(R, d_seed)  # the seed latent is compressed before the MLP
        self.net = ResMLP(R + 32, d_seed + d_cond_rest, R, width)
        self.scheduler = DDIMScheduler(
            num_train_timesteps=n_train_timesteps, beta_schedule="squaredcos_cap_v2",
            clip_sample=False, set_alpha_to_one=True, prediction_type=prediction_type,
        )

    def pred(self, y_t, t, c):
        c = torch.cat([self.seed_proj(c[:, : self.R]), c[:, self.R:]], 1)
        t = time_emb(t.float() / self.scheduler.config.num_train_timesteps)
        return self.net(torch.cat([y_t, t], 1), c)

    def fit(self, Y, C, steps, lr=3e-4, bs=512, seed=0, Y_old=None, C_old=None, new_share=1.0):
        """
        Denoising training on targets Y given conditions C, from the current weights. With Y_old /
        C_old (self-replay), every batch is new_share from (Y, C) and the rest from (Y_old, C_old),
        drawn by index (no repeated copies of the data on the GPU).
        """
        g = torch.Generator(device=Y.device).manual_seed(seed)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
        n_new = bs if Y_old is None else round(new_share * bs)
        self.train()
        for _ in range(steps):
            i = torch.randint(0, len(Y), (n_new,), device=Y.device, generator=g)
            y, c = Y[i], C[i]
            if Y_old is not None:
                j = torch.randint(0, len(Y_old), (bs - n_new,), device=Y.device, generator=g)
                y, c = torch.cat([y, Y_old[j]]), torch.cat([c, C_old[j]])
            noise = torch.randn(y.shape, device=Y.device, generator=g)
            t = torch.randint(0, self.scheduler.config.num_train_timesteps, (bs,), device=Y.device, generator=g)
            target = {"epsilon": noise, "sample": y,
                      "v_prediction": self.scheduler.get_velocity(y, noise, t)}[self.scheduler.config.prediction_type]
            loss = F.mse_loss(self.pred(self.scheduler.add_noise(y, noise, t), t, c), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        self.eval()
        return loss.item()

    @torch.no_grad()
    def sample(self, C, n_steps, generator=None):
        y = torch.randn((len(C), self.R), device=C.device, generator=generator)
        self.scheduler.set_timesteps(n_steps)
        for t in self.scheduler.timesteps:
            tt = torch.full((len(C),), int(t), device=C.device, dtype=torch.long)
            y = self.scheduler.step(self.pred(y, tt, C), int(t), y).prev_sample
        return y


# ---------------------------------------------------------------------- algorithm
class GenReplay(ER):
    def __init__(self, n_tasks, cfg, **policy_kwargs):
        super().__init__(n_tasks=n_tasks, cfg=cfg, **policy_kwargs)
        # stored latents carry the task embedding as the U-Net sees it; a trained projection would drift
        assert not cfg.policy.get("project_language", False), "[error] GenReplay needs policy.project_language=false"
        self.store = []  # per past task: seeds, seed latents, members' side information, offset stats
        self.gen = None  # OffsetDiffusion, shared over all tasks
        self.seed_loader = None

    def _image_dim(self):
        """Dims of the image part of the latent (the rgb keys come first in the global condition)."""
        dims = self.policy.latent_dims()
        rgb = list(self.cfg.data.obs.modality.rgb)
        assert list(dims)[: len(rgb)] == rgb, dims
        return sum(dims[k] for k in rgb)

    @staticmethod
    def _gen_cond(seed_latent, low, actions):
        """Generator condition: F_j(s), proprio + task embedding, action chunk."""
        return torch.cat([seed_latent, low, actions.flatten(1)], 1)

    def _entry_cond(self, e):
        return self._gen_cond(e["seed_latent"][e["member_seed"]], e["low"], e["actions"])

    # ------------------------------------------------------------------ end of a task
    @torch.no_grad()
    def _encode(self, dataset):
        loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=self.cfg.train.num_workers)
        self.policy.eval()
        out = [self.policy.encode_latents(self.map_tensor_to_device(d)) for d in loader]
        self.policy.train()
        return torch.cat([c.float() for c, _ in out]), torch.cat([a.float() for _, a in out])

    def end_task(self, dataset, task_id, benchmark, env=None):
        super().end_task(dataset, task_id, benchmark)  # self.datasets.append(dataset)
        lc = self.cfg.lifelong
        folder = os.path.join(self.experiment_dir, "gen_replay")
        entry_path = os.path.join(folder, f"task{task_id}.pt")
        gen_path = os.path.join(folder, f"generator_task{task_id}.pt")
        if os.path.exists(entry_path):  # resumed run: the encoder is no longer F_j
            self.store.append(torch.load(entry_path, map_location=self.cfg.device))
            if self.gen is None:
                self.gen = self._new_generator(self.store[-1])
            self.gen.load_state_dict(torch.load(gen_path, map_location=self.cfg.device))
            print(f"[info] GenReplay: task {task_id} and generator loaded from {folder}")
            return

        t0 = time.time()
        R = self._image_dim()
        cond, actions = self._encode(dataset)
        X = cond[:, :R]
        k = max(2, math.ceil(lc.seed_fraction * len(X)))
        seeds = kmeans_medoids(X, k, torch.Generator().manual_seed(self.cfg.seed * 1000 + task_id), n_init=lc.kmeans_n_init)
        assign = torch.cdist(X, X[seeds]).argmin(1)  # nearest seed of every sample
        member = torch.ones(len(X), dtype=torch.bool, device=X.device)
        member[seeds] = False
        offsets = (X - X[seeds][assign])[member]
        e = {
            "seeds": seeds.cpu(),
            "seed_latent": X[seeds],
            "member_seed": assign[member],
            "low": cond[member, R:],
            "actions": actions[member],
            "mu": offsets.mean(0),
            "sd": offsets.std(0).clamp(min=1e-6),
        }

        # generator stage: the new task's standardized offsets + self-replay of the older tasks
        if self.gen is None:
            self.gen = self._new_generator(e)
        Y, C = (offsets - e["mu"]) / e["sd"], self._entry_cond(e)
        Y_old = C_old = None
        if self.store:
            C_old = torch.cat([self._entry_cond(old) for old in self.store])
            g = torch.Generator(device=C_old.device).manual_seed(self.cfg.seed * 1000 + task_id)
            Y_old = torch.cat([self.gen.sample(C_old[i: i + 4096], lc.gen_sample_steps, g)
                               for i in range(0, len(C_old), 4096)])
        # trained only here: the policy's optimizer does not hold its parameters, and replay samples
        # from it under no_grad
        loss = self.gen.fit(Y, C, lc.gen_train_steps, seed=self.cfg.seed * 1000 + task_id,
                            Y_old=Y_old, C_old=C_old, new_share=lc.gen_new_task_share)
        n_old = 0 if Y_old is None else len(Y_old)

        os.makedirs(folder, exist_ok=True)
        torch.save(self.gen.state_dict(), gen_path)
        torch.save(e, entry_path)  # written last: marks the task as complete for resume
        self.store.append(e)
        # return the generator stage's cached GPU memory: runs share a GPU with each other's simulators
        torch.cuda.empty_cache()
        n_gen = sum(p.numel() for p in self.gen.parameters())
        print(f"[info] GenReplay: task {task_id}: {len(seeds)} k-means seeds of {len(X)} samples "
              f"({len(seeds) / len(X):.2%}); generator ({n_gen / 1e6:.1f} M params, {2 * n_gen / 1e6:.0f} MB fp16) "
              f"trained on {int(member.sum())} new offsets + {n_old} self-replayed, final loss {loss:.3f}, "
              f"{time.time() - t0:.0f} s")

    def _new_generator(self, e):
        R = e["seed_latent"].shape[1]
        d_rest = self._entry_cond(e).shape[1] - R
        lc = self.cfg.lifelong
        return OffsetDiffusion(R, d_rest, lc.gen_width, lc.gen_train_timesteps, lc.gen_prediction_type).to(self.cfg.device)

    # ------------------------------------------------------------------ replay while training a task
    def start_task(self, task):
        Sequential.start_task(self, task)  # not ER.start_task (its truncated per-task buffers)
        self.seed_loader = None
        if self.current_task <= 0:
            return
        assert len(self.store) == len(self.datasets) == task, "[error] GenReplay store out of sync"
        dev = self.cfg.device
        # raw seeds of all past tasks, in the order of the concatenated seed tables below
        seeds = ConcatDataset([Subset(ds, e["seeds"].tolist()) for ds, e in zip(self.datasets, self.store)])
        self.seed_loader = iter(DataLoader(
            Indexed(seeds), batch_size=max(1, round(self.cfg.lifelong.replay_ratio * self.cfg.train.batch_size)),
            num_workers=self.cfg.train.num_workers, sampler=EndlessRandomSampler(len(seeds), self.cfg.seed + task)))

        # members of all past tasks (index into the global seed table)
        base = torch.cumsum(torch.tensor([0] + [len(e["seeds"]) for e in self.store[:-1]]), 0).tolist()
        self.seed_latent = torch.cat([e["seed_latent"] for e in self.store])
        self.m_seed = torch.cat([e["member_seed"] + b for e, b in zip(self.store, base)])
        self.m_task = torch.cat([torch.full((len(e["member_seed"]),), j, device=dev) for j, e in enumerate(self.store)])
        self.m_low = torch.cat([e["low"] for e in self.store])
        self.m_actions = torch.cat([e["actions"] for e in self.store])
        self.mu = torch.stack([e["mu"] for e in self.store])
        self.sd = torch.stack([e["sd"] for e in self.store])
        # members of every seed's cluster: m_order[start[s]: start[s] + count[s]]
        self.m_order = torch.argsort(self.m_seed)
        self.count = torch.bincount(self.m_seed, minlength=len(self.seed_latent))
        self.start = torch.cumsum(self.count, 0) - self.count
        self.rng = torch.Generator(device=dev).manual_seed(self.cfg.seed + task)
        print(f"[info] GenReplay: {len(seeds)} raw seeds + {len(self.m_seed)} generated members of {task} past tasks")

    def observe(self, data):
        if self.seed_loader is None:
            return Sequential.observe(self, data)
        R = self.seed_latent.shape[1]
        buf = next(self.seed_loader)
        sidx = buf.pop("seed_index").to(self.cfg.device)
        n_cur = data["actions"].shape[0]
        data = self.map_tensor_to_device(merge_datas(data, buf))

        # one random member per replayed seed (seeds without members are skipped)
        cnt = self.count[sidx]
        r = (torch.rand(len(sidx), device=sidx.device, generator=self.rng) * cnt.clamp(min=1)).long()
        mem = self.m_order[(self.start[sidx] + r)[cnt > 0]]
        C = self._gen_cond(self.seed_latent[self.m_seed[mem]], self.m_low[mem], self.m_actions[mem])
        task = self.m_task[mem]
        offsets = self.gen.sample(C, self.cfg.lifelong.gen_sample_steps, self.rng) * self.sd[task] + self.mu[task]

        self.optimizer.zero_grad()
        policy = self.policy
        batch = policy._dp_batch(data)
        cond = policy.dp.obs_encoder(policy.dp.normalizer.normalize(batch["obs"]))  # current + seeds, F_t
        members = torch.cat([cond[n_cur:, :R][cnt > 0] + offsets, self.m_low[mem]], 1)
        actions = torch.cat([batch["action"], self.m_actions[mem]], 0)
        loss = policy.dp.compute_loss_from_global_cond(
            torch.cat([cond, members], 0), policy.dp.normalizer["action"].normalize(actions))
        (self.loss_scale * loss).backward()
        if self.cfg.train.grad_clip is not None:
            nn.utils.clip_grad_norm_(policy.parameters(), self.cfg.train.grad_clip)
        self.optimizer.step()
        return loss.item()
