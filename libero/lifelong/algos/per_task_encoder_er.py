import contextlib
import copy
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from libero.lifelong.algos.base import Sequential
from libero.lifelong.algos.rand_er import RandER


class PerTaskEncoderER(RandER):
    """
    Per-task obs encoder + 100% latent replay for the shared diffusion head (supervisor's
    "upper bound" for seeded-generator latent replay, 2026-12-13).

    The policy splits into the obs encoder F (dp.obs_encoder, plus policy.language_encoder if
    policy.project_language) and the U-Net head H. F keeps training across tasks (as Sequential),
    but at the end of every task j:
      1. F is snapshotted as F_j (CPU, <run>/task{j}_encoder.pt), never changed again;
      2. latent_fraction of task j's training transitions are encoded with F_j in eval mode (center
         crop): global condition z = F_j(obs) and the unnormalized action chunk
         (<run>/task{j}_latents.pt).
    While training task t > 0 every batch is B current-task raw samples through the live F_t into H
    plus replay_ratio * B stored latents of tasks < t straight into H (RandER's latent path, endless
    random permutations): the stored latents send gradients into H only.
    Evaluation of task j (task-aware: the task id picks the encoder) runs with F_j swapped in
    (task_encoder(j), used by metric.py); the newest / current task uses the live encoder.
    The stored latents never go stale: F_j is frozen and is task j's test-time encoder.

    lifelong.encoder_init: previous (F_t starts from F_{t-1}) | initial (re-initialized to the
    weights at construction every task, ablation).
    lifelong.check_swap: smoke-test assertions (swap round trip, stored latents reproduced by the
    swapped encoder, no encoder gradient from the latent part of the loss).
    """

    def __init__(self, n_tasks, cfg):
        super().__init__(n_tasks, cfg)
        assert int(cfg.get("pretrain_n_tasks", 0) or 0) == 0, "[error] PerTaskEncoderER needs pretrain_n_tasks=0"
        assert not cfg.policy.get("freeze_obs_encoder", False), "[error] PerTaskEncoderER trains the encoder"
        self.encoder_snapshots = {}  # task id -> encoder state dict (CPU)
        self.latent_store = {}  # task id -> (cond (N, D), actions (N, horizon, ac_dim)), CPU
        self.latent_meta = {}  # task id -> {"n_stored", "n_task"}
        self.latent_cond = None
        self.initial_encoder_state = None
        if cfg.lifelong.get("encoder_init", "previous") == "initial":
            self.initial_encoder_state = self._encoder_state()

    # ------------------------------------------------------------------
    # encoder snapshots
    # ------------------------------------------------------------------
    def _encoder_modules(self):
        mods = {"obs_encoder": self.policy.dp.obs_encoder}
        if self.policy.language_encoder is not None:
            mods["language_encoder"] = self.policy.language_encoder
        return mods

    def _encoder_state(self):
        """Deep copy of the encoder weights on the CPU."""
        return {
            name: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            for name, m in self._encoder_modules().items()
        }

    def _load_encoder(self, state):
        # in-place copy: parameter identities (optimizer state) and train / eval mode are kept
        for name, m in self._encoder_modules().items():
            m.load_state_dict(state[name])

    def encoder_bytes(self):
        """fp32 bytes of one encoder (parameters of the obs encoder and the language projection)."""
        return int(sum(4 * p.numel() for m in self._encoder_modules().values() for p in m.parameters()))

    def _snapshot(self, task_id):
        path = os.path.join(self.experiment_dir, f"task{task_id}_encoder.pt")
        if task_id not in self.encoder_snapshots and os.path.exists(path):
            self.encoder_snapshots[task_id] = torch.load(path, map_location="cpu")
        return self.encoder_snapshots.get(task_id)

    @contextlib.contextmanager
    def task_encoder(self, task_id):
        """Evaluate task task_id with its own encoder F_j; the live encoder is restored afterwards,
        also after an exception (dead simulator worker -> retry in evaluate_one_task_success).
        The current task (snapshot = live weights, or not yet taken) uses the live encoder."""
        snap = None if task_id == self.current_task else self._snapshot(task_id)
        if snap is None:
            yield
            return
        live = self._encoder_state()
        try:
            self._load_encoder(snap)
            yield
        finally:
            self._load_encoder(live)

    # ------------------------------------------------------------------
    # task hooks
    # ------------------------------------------------------------------
    def start_task(self, task):
        # skip RandER / ER buffer building
        Sequential.start_task(self, task)
        if task > 0 and self.initial_encoder_state is not None:
            self._load_encoder(self.initial_encoder_state)
            print(f"[info] task {task}: encoder re-initialized (encoder_init=initial)")
        self.latent_cond = None
        if task == 0:
            self.replay_cost = {}
            return
        past = [self.latent_store[j] for j in range(task)]
        self.latent_cond = torch.cat([c for c, _ in past]).to(self.cfg.device).contiguous()
        self.latent_actions = torch.cat([a for _, a in past]).to(self.cfg.device).contiguous()
        self.latent_generator = torch.Generator(device=self.latent_cond.device)
        self.latent_generator.manual_seed(self.cfg.seed + task)
        self.latent_perm, self.latent_pos = None, 0
        self.replay_batch_size = max(
            1, round(self.cfg.lifelong.get("replay_ratio", 1.0) * self.cfg.train.batch_size)
        )
        self.buffer = None
        n = int(len(self.latent_cond))
        self.replay_cost = {"n_buffer": n, "n_past": int(sum(self.latent_meta[j]["n_task"] for j in range(task)))}
        self.replay_cost.update(self._buffer_bytes(raw=False))
        # storage during task t: the t frozen snapshots + the live encoder, latents of tasks < t
        self.replay_cost.update(self._storage(n_encoders=task + 1, n_latents=n, prefix="during_task_"))
        self.replay_cost["latent_dim"] = int(self.latent_cond.shape[1])
        print(f"[info] PerTaskEncoderER task {task}: {n} stored latents of tasks 0-{task - 1}, "
              f"{task} encoder snapshots")
        if self.cfg.lifelong.get("check_swap", False):
            self._check_no_encoder_leak()
            self._check_stale(task - 1)

    def _storage(self, n_encoders, n_latents, prefix=""):
        enc = self.encoder_bytes()
        lat = self._latent_bytes_per_sample()
        return {
            f"{prefix}n_encoders": int(n_encoders),
            f"{prefix}n_latents": int(n_latents),
            f"{prefix}encoder_bytes_each": enc,
            f"{prefix}encoders_bytes": int(n_encoders * enc),
            f"{prefix}latents_bytes": int(n_latents * lat),
            f"{prefix}total_bytes": int(n_encoders * enc + n_latents * lat),
        }

    def _latent_bytes_per_sample(self):
        """As RandER._buffer_bytes(raw=False): float32 cond dims without task_emb (one vector per task)
        plus the float32 action chunk."""
        action_bytes = 4 * self.cfg.policy.horizon * self.cfg.shape_meta["ac_dim"]
        dims = self.policy.latent_dims()
        return int(action_bytes + 4 * sum(d for k, d in dims.items() if k != "task_emb"))

    def end_task(self, dataset, task_id, benchmark, env=None):
        """Snapshot F_j and encode latent_fraction of task j's training data with it."""
        self.datasets.append(dataset)
        snap = self._encoder_state()
        self.encoder_snapshots[task_id] = snap
        torch.save(snap, os.path.join(self.experiment_dir, f"task{task_id}_encoder.pt"))
        self._encode_task(dataset, task_id)
        if self.cfg.lifelong.get("check_swap", False):
            self._check_swap(dataset, task_id)
        self._write_storage(task_id)

    def restore_task(self, dataset, task_id, benchmark):
        """Resume (main.py): load F_j and task j's latents from disk instead of re-encoding with the
        last checkpoint's encoder (that would be F_last, not F_j)."""
        self.datasets.append(dataset)
        enc_path = os.path.join(self.experiment_dir, f"task{task_id}_encoder.pt")
        lat_path = os.path.join(self.experiment_dir, f"task{task_id}_latents.pt")
        assert os.path.exists(enc_path) and os.path.exists(lat_path), (
            f"[error] resume: {enc_path} / {lat_path} missing"
        )
        self.encoder_snapshots[task_id] = torch.load(enc_path, map_location="cpu")
        d = torch.load(lat_path, map_location="cpu")
        self.latent_store[task_id] = (d["cond"], d["actions"])
        self._set_meta(task_id, d)
        print(f"[info] resume: task {task_id} encoder and {len(d['cond'])} latents loaded from disk")

    def _set_meta(self, task_id, d):
        self.latent_meta[task_id] = {"n_stored": int(len(d["cond"])), "n_task": int(d["n_task"])}

    @torch.no_grad()
    def _encode_task(self, dataset, task_id):
        t0 = time.time()
        frac = float(self.cfg.lifelong.get("latent_fraction", 1.0))
        n = len(dataset)
        if frac >= 1.0:
            idx = np.arange(n)
        else:
            rng = np.random.default_rng(self.cfg.seed + 1000 + task_id)
            idx = np.sort(rng.choice(n, size=max(1, round(frac * n)), replace=False))
        loader = DataLoader(Subset(dataset, idx.tolist()), batch_size=128, shuffle=False,
                            num_workers=self.cfg.train.num_workers)
        was_training = self.policy.training
        self.policy.eval()  # center crop, as at test time
        conds, actions = [], []
        try:
            for data in loader:
                cond, act = self.policy.encode_latents(self.map_tensor_to_device(data))
                conds.append(cond.float().cpu())
                actions.append(act.float().cpu())
        finally:
            self.policy.train(was_training)
        d = {"cond": torch.cat(conds), "actions": torch.cat(actions), "indices": torch.from_numpy(idx),
             "n_task": n}
        torch.save(d, os.path.join(self.experiment_dir, f"task{task_id}_latents.pt"))
        self.latent_store[task_id] = (d["cond"], d["actions"])
        self._set_meta(task_id, d)
        print(f"[info] PerTaskEncoderER task {task_id}: encoded {len(idx)} of {n} transitions "
              f"(cond dim {d['cond'].shape[1]}) in {time.time() - t0:.0f} s")

    def _write_storage(self, task_id):
        """Storage after task k (k + 1 encoders, latents of tasks 0..k) into task{k}_cost.json."""
        n_lat = sum(len(self.latent_store[j][0]) for j in range(task_id + 1))
        storage = self._storage(n_encoders=task_id + 1, n_latents=n_lat, prefix="after_task_")
        storage["latent_bytes_per_sample"] = self._latent_bytes_per_sample()
        storage["latent_fraction"] = float(self.cfg.lifelong.get("latent_fraction", 1.0))
        path = os.path.join(self.experiment_dir, f"task{task_id}_cost.json")
        cost = json.load(open(path)) if os.path.exists(path) else {}
        cost.update(storage)
        with open(path, "w") as f:
            json.dump(cost, f, indent=2)
        print(f"[info] PerTaskEncoderER storage after task {task_id}: {task_id + 1} x "
              f"{storage['after_task_encoder_bytes_each'] / 1e6:.1f} MB encoders + {n_lat} x "
              f"{storage['latent_bytes_per_sample']} B latents = {storage['after_task_total_bytes'] / 1e9:.3f} GB")

    # ------------------------------------------------------------------
    # smoke-test checks (lifelong.check_swap)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _fixed_loss(self, dataset, n_batches=2):
        """Eval-mode loss on the first batches with fixed diffusion noise / timesteps."""
        loader = DataLoader(dataset, batch_size=self.cfg.eval.batch_size, shuffle=False, num_workers=0)
        was_training = self.policy.training
        self.policy.eval()
        state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        cpu_state = torch.get_rng_state()
        losses = []
        try:
            for i, data in enumerate(loader):
                if i == n_batches:
                    break
                torch.manual_seed(1234 + i)
                losses.append(self.policy.compute_loss(self.map_tensor_to_device(data)).item())
        finally:
            torch.set_rng_state(cpu_state)
            if state is not None:
                torch.cuda.set_rng_state(state)
            self.policy.train(was_training)
        return float(np.mean(losses))

    def _check_swap(self, dataset, task_id):
        """Eval loss of task j with F_j swapped in (loaded back from disk) == live model's."""
        live_loss = self._fixed_loss(dataset)
        before = self._encoder_state()
        cur, self.current_task = self.current_task, -1  # force the swap for the current task
        self.encoder_snapshots.pop(task_id)  # round trip through task{j}_encoder.pt
        try:
            with self.task_encoder(task_id):
                swap_loss = self._fixed_loss(dataset)
        finally:
            self.current_task = cur
        after = self._encoder_state()
        same = all(torch.equal(before[m][k], after[m][k]) for m in before for k in before[m])
        print(f"[check] swap task {task_id}: live loss {live_loss:.6f}, F_{task_id} loss {swap_loss:.6f}, "
              f"live weights restored: {same}")
        assert abs(live_loss - swap_loss) < 1e-5 and same, "[error] encoder swap check failed"

    @torch.no_grad()
    def _check_stale(self, j):
        """At the start of task t: the stored latents of task j = t-1 are reproduced by F_j swapped in,
        while the live encoder, being about to change, is still F_j here (so also compare after a
        perturbation of the live weights to show the swap matters)."""
        ds = self.datasets[j]
        d = torch.load(os.path.join(self.experiment_dir, f"task{j}_latents.pt"), map_location="cpu")
        # the first batch of the encoding pass (same batch size 128: TF32 convolutions on Ampere differ by ~1e-3
        # between batch sizes, smoke test 2026-12-13)
        idx = d["indices"][:128].tolist()
        data = next(iter(DataLoader(Subset(ds, idx), batch_size=128, shuffle=False, num_workers=0)))
        data = self.map_tensor_to_device(data)
        live = self._encoder_state()
        # perturb the live encoder (stands in for F_t after training on task t)
        for p in self.policy.dp.obs_encoder.parameters():
            p.add_(0.01 * torch.randn_like(p))
        was_training = self.policy.training
        self.policy.eval()
        try:
            perturbed = self.policy.encode_latents(data)[0].cpu()
            with self.task_encoder(j):
                swapped = self.policy.encode_latents(data)[0].cpu()
        finally:
            self.policy.train(was_training)
            self._load_encoder(live)
        stored = d["cond"][:128]
        err_swap = (swapped - stored).abs().max().item()
        err_pert = (perturbed - stored).abs().max().item()
        scale = stored.abs().max().item()
        print(f"[check] task {j} latents: max |F_j(x) - stored| {err_swap:.2e}, "
              f"perturbed live encoder {err_pert:.2e}, max |stored| {scale:.2e}")
        assert err_swap < 1e-3 * scale and err_swap < 1e-2 * err_pert, "[error] stored latents not reproduced by F_j"

    def _check_no_encoder_leak(self):
        """The latent part of the loss sends no gradient into the encoder."""
        idx = torch.arange(min(8, len(self.latent_cond)), device=self.latent_cond.device)
        self.policy.zero_grad(set_to_none=True)
        nact = self.policy.dp.normalizer["action"].normalize(self.latent_actions[idx])
        loss = self.policy.dp.compute_loss_from_global_cond(self.latent_cond[idx], nact)
        loss.backward()
        enc = [p for m in self._encoder_modules().values() for p in m.parameters()]
        leak = sum(0.0 if p.grad is None else p.grad.abs().sum().item() for p in enc)
        head = sum(0.0 if p.grad is None else p.grad.abs().sum().item() for p in self.policy.dp.model.parameters())
        self.policy.zero_grad(set_to_none=True)
        print(f"[check] latent-only loss: encoder grad sum {leak:.3e}, head grad sum {head:.3e}")
        assert leak == 0.0 and head > 0.0, "[error] encoder leak check failed"
