import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from libero.lifelong.algos.base import Sequential
from libero.lifelong.algos.gen_replay import GenReplay, OffsetDiffusion, kmeans_medoids
from libero.lifelong.algos.per_task_encoder_er import PerTaskEncoderER


class PerTaskEncoderGenER(PerTaskEncoderER):
    """
    PerTaskEncoderER with generated instead of stored latents (no images of past tasks are kept).

    At the end of task j the encoder is snapshotted as F_j (as PerTaskEncoderER) and all samples x of
    the task are encoded with it. Kept of them:
      - seeds s (seed_fraction, k-means medoids of the image latents): the latent F_j(s) and the action
        chunk (GenReplay keeps the raw images instead, because its shared encoder drifts)
      - every other sample ("member"): its nearest seed, action chunk and proprio
      - per-dimension mean / std of the task's offsets
    One generator for all tasks (GenReplay's OffsetDiffusion, same training: new task + self-replay)
    models the offsets F_j(x) - F_j(s(x)) given F_j(s), proprio, action chunk and task embedding.

    While training task t the head gets, next to the current batch, replay_ratio * B past samples drawn
    uniformly from all past samples (as PerTaskEncoderER with latent_fraction 1.0, which is therefore
    this method with a perfect generator): members as F_j(s) + freshly generated offset, seeds as
    stored. F_j is frozen, so the seed latents never go stale; replay gives no encoder gradient.
    """

    def __init__(self, n_tasks, cfg):
        super().__init__(n_tasks, cfg)
        assert not cfg.policy.get("project_language", False), "[error] needs policy.project_language=false"
        self.store = []  # per past task: seeds, member side information, offset stats
        self.gen = None

    # ------------------------------------------------------------------ end of a task
    def _paths(self, task_id):
        return (os.path.join(self.experiment_dir, "gen_replay", f"task{task_id}.pt"),
                os.path.join(self.experiment_dir, "gen_replay", f"generator_task{task_id}.pt"))

    def _new_generator(self, e):
        lc = self.cfg.lifelong
        d_rest = e["low"].shape[1] + e["actions"].flatten(1).shape[1]
        return OffsetDiffusion(e["seed_latent"].shape[1], d_rest, lc.gen_width, lc.gen_train_timesteps,
                               lc.gen_prediction_type).to(self.cfg.device)

    @staticmethod
    def _entry_cond(e):
        return GenReplay._gen_cond(e["seed_latent"][e["member_seed"]], e["low"], e["actions"])

    @torch.no_grad()
    def _encode_all(self, dataset):
        loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=self.cfg.train.num_workers)
        was_training = self.policy.training
        self.policy.eval()  # center crop, as at test time
        try:
            out = [self.policy.encode_latents(self.map_tensor_to_device(d)) for d in loader]
        finally:
            self.policy.train(was_training)
        return torch.cat([c.float() for c, _ in out]), torch.cat([a.float() for _, a in out])

    def _encode_task(self, dataset, task_id):
        """Called by PerTaskEncoderER.end_task after the snapshot: seeds, side information, generator."""
        t0 = time.time()
        lc = self.cfg.lifelong
        assert len(self.store) == task_id, "[error] store out of sync"
        cond, actions = self._encode_all(dataset)
        if lc.get("check_swap", False):  # smoke test only: true latents for _check_stale
            torch.save({"cond": cond.cpu(), "indices": torch.arange(len(cond))},
                       os.path.join(self.experiment_dir, f"task{task_id}_latents.pt"))
        R = GenReplay._image_dim(self)
        X = cond[:, :R]
        k = max(2, math.ceil(lc.seed_fraction * len(X)))
        run_seed = self.cfg.seed * 1000 + task_id
        seeds = kmeans_medoids(X, k, torch.Generator().manual_seed(run_seed), n_init=lc.kmeans_n_init)
        assign = torch.cdist(X, X[seeds]).argmin(1)
        member = torch.ones(len(X), dtype=torch.bool, device=X.device)
        member[seeds] = False
        offsets = (X - X[seeds][assign])[member]
        e = {
            "seeds": seeds, "seed_latent": X[seeds].clone(), "seed_low": cond[seeds, R:], "seed_actions": actions[seeds],
            "member_seed": assign[member], "low": cond[member, R:], "actions": actions[member],
            "mu": offsets.mean(0), "sd": offsets.std(0).clamp(min=1e-6),
        }
        if self.gen is None:
            self.gen = self._new_generator(e)
        g = torch.Generator(device=X.device).manual_seed(run_seed)

        def sample(C):
            return torch.cat([self.gen.sample(C[i:i + 4096], lc.gen_sample_steps, g) for i in range(0, len(C), 4096)])

        Y, C = (offsets - e["mu"]) / e["sd"], self._entry_cond(e)
        Y_old = C_old = None
        if self.store:
            C_old = torch.cat([self._entry_cond(old) for old in self.store])
            Y_old = sample(C_old)
        loss = self.gen.fit(Y, C, lc.gen_train_steps, seed=run_seed, Y_old=Y_old, C_old=C_old,
                            new_share=lc.gen_new_task_share)
        # squared error of the replayed image latents in units of the offset variance (seed only: replaying
        # F_j(s) itself; 1.0: the mean offset; 2.0: an offset with the right spread but unrelated to x)
        err = (sample(C) - Y).pow(2).mean().item()
        err_seed = (offsets / e["sd"]).pow(2).mean().item()

        entry_path, gen_path = self._paths(task_id)
        os.makedirs(os.path.dirname(entry_path), exist_ok=True)
        torch.save(self.gen.state_dict(), gen_path)
        torch.save(e, entry_path)
        self.store.append(e)
        torch.cuda.empty_cache()
        print(f"[info] PerTaskEncoderGenER task {task_id}: {len(seeds)} seeds of {len(X)} samples, generator "
              f"trained on {len(Y)} new + {0 if Y_old is None else len(Y_old)} self-replayed offsets, final loss "
              f"{loss:.3f}, new-task sample error {err:.3f} (seed only {err_seed:.3f}), {time.time() - t0:.0f} s")

    def restore_task(self, dataset, task_id, benchmark):
        self.datasets.append(dataset)
        entry_path, gen_path = self._paths(task_id)
        self.encoder_snapshots[task_id] = torch.load(
            os.path.join(self.experiment_dir, f"task{task_id}_encoder.pt"), map_location="cpu")
        self.store.append(torch.load(entry_path, map_location=self.cfg.device))
        if self.gen is None:
            self.gen = self._new_generator(self.store[-1])
        self.gen.load_state_dict(torch.load(gen_path, map_location=self.cfg.device))
        self.gen.eval()
        print(f"[info] resume: task {task_id} encoder, seeds and generator loaded from disk")

    # ------------------------------------------------------------------ storage (fp32, seed index int16)
    def _store_bytes(self, prefix):
        """Everything kept besides the encoders. As PerTaskEncoderER, without the task embedding (one
        vector per task)."""
        n_task_emb = self.policy.latent_dims().get("task_emb", 0)
        seeds = members = stats = 0
        for e in self.store:
            side = 4 * (e["low"].shape[1] - n_task_emb) + 4 * e["actions"][0].numel()
            seeds += len(e["seed_latent"]) * (4 * e["seed_latent"].shape[1] + side)
            members += len(e["member_seed"]) * (side + 2)
            stats += 4 * (e["mu"].numel() + e["sd"].numel())
        gen = 4 * sum(p.numel() for p in self.gen.parameters())
        return {f"{prefix}seeds_bytes": int(seeds), f"{prefix}members_bytes": int(members),
                f"{prefix}offset_stats_bytes": int(stats), f"{prefix}generator_bytes": int(gen)}

    def _gen_storage(self, n_encoders, prefix):
        parts = self._store_bytes(prefix)
        enc = self.encoder_bytes()
        return {f"{prefix}n_encoders": int(n_encoders), f"{prefix}encoder_bytes_each": enc,
                f"{prefix}encoders_bytes": int(n_encoders * enc), **parts,
                f"{prefix}total_bytes": int(n_encoders * enc + sum(parts.values()))}

    def _write_storage(self, task_id):
        storage = self._gen_storage(task_id + 1, "after_task_")
        path = os.path.join(self.experiment_dir, f"task{task_id}_cost.json")
        cost = json.load(open(path)) if os.path.exists(path) else {}
        cost.update(storage)
        with open(path, "w") as f:
            json.dump(cost, f, indent=2)
        print(f"[info] PerTaskEncoderGenER storage after task {task_id}: " + ", ".join(
            f"{k[len('after_task_'):-len('_bytes')]} {v / 1e6:.1f} MB" for k, v in storage.items() if k.endswith("_bytes")))

    # ------------------------------------------------------------------ replay
    def start_task(self, task):
        Sequential.start_task(self, task)
        if task > 0 and self.initial_encoder_state is not None:
            self._load_encoder(self.initial_encoder_state)
        self.buffer, self.latent_cond, self.replay_cost = None, None, {}
        if task == 0:
            return
        assert len(self.store) == task, "[error] store out of sync"
        dev = self.cfg.device
        base, b = [], 0
        for e in self.store:
            base.append(b)
            b += len(e["seed_latent"])
        self.seed_latent = torch.cat([e["seed_latent"] for e in self.store])
        # table of all past samples: first all members, then all seeds
        self.p_seed = torch.cat([e["member_seed"] + b for e, b in zip(self.store, base)]
                                + [torch.arange(len(self.seed_latent), device=dev)])
        self.n_members = len(self.p_seed) - len(self.seed_latent)
        self.p_low = torch.cat([e["low"] for e in self.store] + [e["seed_low"] for e in self.store])
        self.p_actions = torch.cat([e["actions"] for e in self.store] + [e["seed_actions"] for e in self.store])
        self.seed_task = torch.cat([torch.full((len(e["seed_latent"]),), j, device=dev) for j, e in enumerate(self.store)])
        self.mu = torch.stack([e["mu"] for e in self.store])
        self.sd = torch.stack([e["sd"] for e in self.store])
        self.rng = torch.Generator(device=dev).manual_seed(self.cfg.seed + task)
        self.perm, self.pos = None, 0
        self.replay_batch_size = max(1, round(self.cfg.lifelong.replay_ratio * self.cfg.train.batch_size))
        n = len(self.p_seed)
        self.replay_cost = {"n_buffer": n, "n_past": sum(len(d) for d in self.datasets), "replay": "generated"}
        self.replay_cost.update(self._gen_storage(task + 1, "during_task_"))
        assert n == self.replay_cost["n_past"], "[error] past samples missing"
        print(f"[info] PerTaskEncoderGenER task {task}: replay of {self.n_members} generated + "
              f"{len(self.seed_latent)} seed latents of tasks 0-{task - 1}")
        if self.cfg.lifelong.get("check_swap", False):
            self.latent_cond, self.latent_actions = self._replay_batch()
            self._check_no_encoder_leak()
            self.latent_cond = None
            self._check_replay()
            self._check_stale(task - 1)

    def _next_indices(self):
        """Endless random permutations of all past samples."""
        n, out, need = len(self.p_seed), [], self.replay_batch_size
        while need > 0:
            if self.perm is None or self.pos >= n:
                self.perm, self.pos = torch.randperm(n, generator=self.rng, device=self.p_seed.device), 0
            take = self.perm[self.pos:self.pos + need]
            self.pos += len(take)
            need -= len(take)
            out.append(take)
        return torch.cat(out)

    @torch.no_grad()
    def _latents(self, idx):
        """(global condition, action chunk) of past samples idx; the members' offsets are generated."""
        seed = self.p_seed[idx]
        image, low, actions = self.seed_latent[seed].clone(), self.p_low[idx], self.p_actions[idx]
        m = idx < self.n_members
        if m.any():
            C = GenReplay._gen_cond(image[m], low[m], actions[m])
            task = self.seed_task[seed[m]]
            image[m] += self.gen.sample(C, self.cfg.lifelong.gen_sample_steps, self.rng) * self.sd[task] + self.mu[task]
        return torch.cat([image, low], 1), actions

    def _replay_batch(self):
        return self._latents(self._next_indices())

    def observe(self, data):
        if self.current_task == 0:
            return Sequential.observe(self, data)
        data = self.map_tensor_to_device(data)
        cond, actions = self._replay_batch()
        self.optimizer.zero_grad()
        loss = self.policy.compute_loss_with_latent_replay(data, cond, actions)
        (self.loss_scale * loss).backward()
        if self.cfg.train.grad_clip is not None:
            nn.utils.clip_grad_norm_([p for p in self.policy.parameters() if p.requires_grad], self.cfg.train.grad_clip)
        self.optimizer.step()
        return loss.item()

    # ------------------------------------------------------------------ smoke-test check
    @torch.no_grad()
    def _check_replay(self):
        """Index bookkeeping of the replay table against the true latents (check_swap runs save them):
        seeds and the members' proprio / task embedding are exact; prints the error of the generated latents."""
        R, m0, s0 = self.seed_latent.shape[1], 0, 0
        for j, e in enumerate(self.store):
            true = torch.load(os.path.join(self.experiment_dir, f"task{j}_latents.pt"), map_location=self.cfg.device)["cond"]
            n_m, n_s = len(e["member_seed"]), len(e["seed_latent"])
            s_idx = self.n_members + s0 + torch.arange(n_s, device=true.device)
            m_idx = m0 + torch.arange(n_m, device=true.device)
            seed_err = (self._latents(s_idx)[0] - true[e["seeds"]]).abs().max().item()
            is_seed = torch.zeros(len(true), dtype=torch.bool, device=true.device)
            is_seed[e["seeds"]] = True
            rest = true[~is_seed]
            gen = torch.cat([self._latents(i)[0] for i in m_idx.split(4096)])
            var = self.sd[j].pow(2)
            err = ((gen[:, :R] - rest[:, :R]).pow(2) / var).mean().item()
            err_seed = ((self.seed_latent[self.p_seed[m_idx]] - rest[:, :R]).pow(2) / var).mean().item()
            low = (gen[:, R:] - rest[:, R:]).abs().max().item()
            print(f"[check] replay task {j}: seed error {seed_err:.2e}, member low-dim error {low:.2e}, "
                  f"image latent error {err:.3f} (seed only {err_seed:.3f})")
            assert low == 0.0 and seed_err == 0.0 and len(rest) == n_m, "[error] replay table check failed"
            m0, s0 = m0 + n_m, s0 + n_s
