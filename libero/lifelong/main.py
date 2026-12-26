import faulthandler
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys
import json
import multiprocessing
import pprint
import threading
import time
from pathlib import Path

import hydra
import numpy as np
import wandb
import yaml
import torch
from easydict import EasyDict
from hydra.utils import to_absolute_path
from omegaconf import OmegaConf

from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark
from libero.lifelong.algos import get_algo_class, get_algo_list
from libero.lifelong.models import get_policy_list
from libero.lifelong.datasets import (
    GroupedTaskDataset,
    SequenceVLDataset,
    get_dataset,
    get_normalizer_stats,
    split_demos,
)
from libero.lifelong.metric import evaluate_loss, evaluate_success
from libero.lifelong.report.interpret_results import write_run_report
from libero.lifelong.report.anchor_er_report import write_anchor_er_report
from libero.libero.utils.torch_utils import torch_load
from libero.lifelong.utils import (
    NpEncoder,
    compute_flops,
    control_seed,
    safe_device,
    torch_load_model,
    create_experiment_dir,
    get_task_embs,
)


# algorithms whose state after a task is fully given by the policy checkpoint and end_task
RESUMABLE_ALGOS = ["Sequential", "SingleTask", "ER", "RandER", "AnchorER", "HybridER", "SeedDriftER"]


def save_report(experiment_dir, generic=True):
    # a failing report must not end a long training run
    # generic=False (runs with pretrain_n_tasks): the generic report assumes every row of the
    # confusion matrix was trained sequentially, the experiment's own analysis covers those runs
    try:
        report = write_run_report(experiment_dir) if generic else None
        if report is not None:
            print(f"[info] wrote {report}")
    except Exception as e:
        print(f"[warning] could not write the report: {e!r}")
    # AnchorER runs: selection statistics in anchorER/report.md
    if os.path.isdir(os.path.join(experiment_dir, "anchorER")):
        try:
            report = write_anchor_er_report(experiment_dir)
            if report is not None:
                print(f"[info] wrote {report}")
        except Exception as e:
            print(f"[warning] could not write the AnchorER report: {e!r}")


def dump_stacks_every(seconds, file=sys.stderr):
    """
    Stack traces of all threads every <seconds>, from a Python thread: it holds the interpreter lock while it reads the
    stacks. faulthandler.dump_traceback_later reads them while the main thread runs on, which can crash the process
    (ss10s_patch_gate_tf_mapped_near_rr2, MemoryError and segfault in the last task of its final evaluation, 2026-12-26).
    A line starts with "Timeout (" as before: experiments/queue.sh counts these to find hung evaluations.
    """
    def loop():
        while True:
            time.sleep(seconds)
            print(f"Timeout ({seconds / 60:.0f} min)!", file=file, flush=True)
            faulthandler.dump_traceback(file=file, all_threads=True)

    threading.Thread(target=loop, daemon=True, name="stack-dumps").start()


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(hydra_cfg):
    # preprocessing
    yaml_config = OmegaConf.to_yaml(hydra_cfg)
    cfg = EasyDict(yaml.safe_load(yaml_config))

    # print configs to terminal
    pp = pprint.PrettyPrinter(indent=2)
    pp.pprint(cfg)

    pp.pprint("Available algorithms:")
    pp.pprint(get_algo_list())

    pp.pprint("Available policies:")
    pp.pprint(get_policy_list())

    # control seed
    control_seed(cfg.seed)

    # prepare lifelong learning
    cfg.folder = cfg.folder or get_libero_path("datasets")
    cfg.bddl_folder = cfg.bddl_folder or get_libero_path("bddl_files")
    cfg.init_states_folder = cfg.init_states_folder or get_libero_path("init_states")

    benchmark = get_benchmark(cfg.benchmark_name)(cfg.data.task_order_index)
    n_manip_tasks = benchmark.n_tasks

    # prepare datasets from the benchmark
    manip_datasets = []
    # held-out demos of every task (data.n_val_demos), None entries without
    val_manip_datasets = []
    descriptions = []
    shape_meta = None
    n_val_demos = cfg.data.get("n_val_demos", 0)

    for i in range(n_manip_tasks):
        # currently we assume tasks from same benchmark have the same shape_meta
        try:
            dataset_path = os.path.join(cfg.folder, benchmark.get_task_demonstration(i))
            train_demos = None
            if n_val_demos > 0:
                train_demos, val_demos = split_demos(dataset_path, n_val_demos)
            task_i_dataset, shape_meta = get_dataset(
                dataset_path=dataset_path,
                obs_modality=cfg.data.obs.modality,
                initialize_obs_utils=(i == 0),
                seq_len=cfg.data.seq_len,
                frame_stack=cfg.data.frame_stack,
                demos=train_demos,
            )
            task_i_val_dataset = None
            if n_val_demos > 0:
                task_i_val_dataset, _ = get_dataset(
                    dataset_path=dataset_path,
                    obs_modality=cfg.data.obs.modality,
                    initialize_obs_utils=False,
                    seq_len=cfg.data.seq_len,
                    frame_stack=cfg.data.frame_stack,
                    demos=val_demos,
                )
        except Exception as e:
            print(
                f"[error] failed to load task {i} name {benchmark.get_task_names()[i]}"
            )
            print(f"[error] {e}")
        print(os.path.join(cfg.folder, benchmark.get_task_demonstration(i)))
        # add language to the vision dataset, hence we call vl_dataset
        task_description = benchmark.get_task(i).language
        descriptions.append(task_description)
        manip_datasets.append(task_i_dataset)
        val_manip_datasets.append(task_i_val_dataset)

    task_embs = get_task_embs(cfg, descriptions)
    benchmark.set_task_embs(task_embs)

    gsz = cfg.data.task_group_size
    if gsz == 1:  # each manipulation task is its own lifelong learning task
        # clone(): the embeddings are views of one tensor. Spawned DataLoader workers get
        # one fd per tensor storage, and Python < 3.9 rejects the resulting duplicate fds
        # ("bad value(s) in fds_to_keep") once several tasks share a DataLoader (multitask).
        # data.truncate_obs: only the frame_stack obs frames the policy reads (see SequenceVLDataset)
        obs_frames_only = bool(cfg.data.get("truncate_obs", False))
        datasets = [
            SequenceVLDataset(ds, emb.clone(), obs_frames_only)
            for (ds, emb) in zip(manip_datasets, task_embs)
        ]
        val_datasets = [
            None if ds is None else SequenceVLDataset(ds, emb.clone(), obs_frames_only)
            for (ds, emb) in zip(val_manip_datasets, task_embs)
        ]
        n_demos = [data.n_demos for data in datasets]
        n_sequences = [data.total_num_sequences for data in datasets]
    else:  # group gsz manipulation tasks into a lifelong task, currently not used
        assert n_val_demos == 0, "[error] data.n_val_demos needs task_group_size 1"
        val_datasets = [None] * (n_manip_tasks // gsz)
        assert (
            n_manip_tasks % gsz == 0
        ), f"[error] task_group_size does not divide n_tasks"
        datasets = []
        n_demos = []
        n_sequences = []
        for i in range(0, n_manip_tasks, gsz):
            dataset = GroupedTaskDataset(
                manip_datasets[i : i + gsz], task_embs[i : i + gsz]
            )
            datasets.append(dataset)
            n_demos.extend([x.n_demos for x in dataset.sequence_datasets])
            n_sequences.extend(
                [x.total_num_sequences for x in dataset.sequence_datasets]
            )

    n_tasks = n_manip_tasks // gsz  # number of lifelong learning tasks
    # tasks trained in this run (max_tasks: stop early, e.g. for short diagnostics)
    n_tasks_run = n_tasks if cfg.max_tasks is None else min(cfg.max_tasks, n_tasks)
    print("\n=================== Lifelong Benchmark Information  ===================")
    print(f" Name: {benchmark.name}")
    print(f" # Tasks: {n_manip_tasks // gsz}")
    for i in range(n_tasks):
        print(f"    - Task {i+1}:")
        for j in range(gsz):
            print(f"        {benchmark.get_task(i*gsz+j).language}")
    print(" # demonstrations: " + " ".join(f"({x})" for x in n_demos))
    print(" # sequences: " + " ".join(f"({x})" for x in n_sequences))
    if n_val_demos > 0:
        print(f" # held-out demonstrations per task: {n_val_demos}")
    print("=======================================================================\n")

    # prepare experiment and update the config
    create_experiment_dir(cfg, reuse_latest=cfg.resume)
    cfg.shape_meta = shape_meta
    # min/max of actions and low-dim obs over all tasks of this run (DiffusionPolicy normalizer)
    cfg.normalizer_stats = get_normalizer_stats(
        manip_datasets, cfg.data.obs.modality.low_dim
    )

    if cfg.use_wandb:
        wandb.init(project="libero", config=cfg)
        wandb.run.name = cfg.experiment_name

    result_summary = {
        "L_conf_mat": np.zeros((n_manip_tasks, n_manip_tasks)),  # loss confusion matrix
        "S_conf_mat": np.zeros((n_manip_tasks, n_manip_tasks)),  # success confusion matrix
        "L_fwd": np.zeros((n_manip_tasks,)),  # loss AUC, how fast the agent learns
        "S_fwd": np.zeros((n_manip_tasks,)),  # success AUC, how fast the agent succeeds
    }

    # resume: continue after the last task that was trained and evaluated
    n_tasks_done = 0
    result_file = os.path.join(cfg.experiment_dir, "result.pt")
    if cfg.resume and os.path.exists(result_file):
        assert cfg.lifelong.algo in RESUMABLE_ALGOS, (
            f"[error] resume is only supported for {RESUMABLE_ALGOS}"
        )
        result_summary = torch_load(result_file)
        # eval.final_only runs count trained (not evaluated) tasks in n_tasks_trained
        n_tasks_done = int(result_summary.get("n_tasks_trained", result_summary.get("n_tasks_evaluated", 0)))
        if int(result_summary.get("n_tasks_evaluated", 0)) >= n_tasks_run:
            print(f"[info] {cfg.experiment_dir} is already finished, nothing to resume")
            return
        # the checkpoints hold the EMA weights, not the raw weights training continues from
        assert not cfg.train.ema.enabled, "[error] resume is not supported with train.ema"
        print(f"[info] resuming {cfg.experiment_dir} after task {n_tasks_done - 1}")

    if cfg.eval.save_sim_states:
        # for saving the evaluate simulation states, so we can replay them later
        for k in range(n_manip_tasks):
            for p in range(k + 1):  # for testing task p when the agent learns to task k
                result_summary[f"k{k}_p{p}"] = [[] for _ in range(cfg.eval.n_eval)]
            for e in range(
                cfg.train.n_epochs + 1
            ):  # for testing task k at the e-th epoch when the agent learns on task k
                if e % cfg.eval.eval_every == 0:
                    result_summary[f"k{k}_e{e//cfg.eval.eval_every}"] = [
                        [] for _ in range(cfg.eval.n_eval)
                    ]

    # define lifelong algorithm
    algo = safe_device(get_algo_class(cfg.lifelong.algo)(n_tasks, cfg), cfg.device)
    # held-out demos of every lifelong task (None entries without data.n_val_demos)
    algo.val_datasets = val_datasets
    if cfg.pretrain_model_path != "":  # load a pretrained model if there is any
        try:
            algo.policy.load_state_dict(torch_load_model(cfg.pretrain_model_path)[0])
        except Exception as e:
            print(
                f"[error] cannot load pretrained model from {cfg.pretrain_model_path}: {e!r}"
            )
            sys.exit(1)
        print(f"[info] loaded pretrained model {cfg.pretrain_model_path}")
    if cfg.policy.get("freeze_obs_encoder", False):
        assert cfg.pretrain_model_path != "", "[error] freeze_obs_encoder needs pretrain_model_path"
        algo.policy.freeze_obs_encoder()
        print("[info] obs encoder frozen")

    # pretrain_n_tasks: the first tasks were learned by the pretrained model (multitask)
    n_pretrain = int(cfg.get("pretrain_n_tasks", 0) or 0)
    if n_pretrain > 0:
        assert cfg.lifelong.algo != "Multitask" and gsz == 1 and cfg.pretrain_model_path != ""
        assert cfg.lifelong.algo in RESUMABLE_ALGOS, f"[error] pretrain_n_tasks needs {RESUMABLE_ALGOS}"
        if n_tasks_done < n_pretrain:
            # success of the pretrained model on its tasks: the row of the pretraining run if it
            # was evaluated there, otherwise evaluated here
            pre_result = os.path.join(os.path.dirname(cfg.pretrain_model_path), "result.pt")
            row = None
            if os.path.exists(pre_result):
                pre = torch_load(pre_result)
                if int(pre.get("n_tasks_evaluated", 0)) == n_pretrain:
                    row = np.asarray(pre["S_conf_mat"])[n_pretrain - 1, :n_pretrain]
                    result_summary["L_conf_mat"][n_pretrain - 1][:n_pretrain] = np.asarray(
                        pre["L_conf_mat"])[n_pretrain - 1, :n_pretrain]
                    print(f"[info] pretrained success from {pre_result}")
            if row is None:
                result_summary["L_conf_mat"][n_pretrain - 1][:n_pretrain] = evaluate_loss(
                    cfg, algo, benchmark, datasets[:n_pretrain])
                row = evaluate_success(cfg=cfg, algo=algo, benchmark=benchmark,
                                       task_ids=list(range(n_pretrain)))
            result_summary["S_conf_mat"][n_pretrain - 1][:n_pretrain] = row
            print(("[Pretrained succ.] " + " %4.2f |" * n_pretrain) % tuple(row))
            result_summary["n_tasks_evaluated"] = n_pretrain
            result_summary["pretrain_n_tasks"] = n_pretrain
            torch.save(result_summary, result_file)
            n_tasks_done = n_pretrain

    if n_tasks_done > 0:
        # state after the last finished task: its best checkpoint (the pretrained model right
        # after the pretraining tasks), and the datasets ER-style algorithms keep for replay
        if n_tasks_done > n_pretrain:
            algo.policy.load_state_dict(
                torch_load_model(
                    os.path.join(cfg.experiment_dir, f"task{n_tasks_done - 1}_model.pth")
                )[0]
            )
        # all tasks trained (only the final evaluation is missing): no replay state needed
        if n_tasks_done < n_tasks_run:
            for i in range(n_tasks_done):
                algo.end_task(datasets[i], i, benchmark)

    print(f"[info] start lifelong learning with algo {cfg.lifelong.algo}")
    GFLOPs, MParams = compute_flops(algo, datasets[0], cfg)
    print(f"[info] policy has {GFLOPs:.1f} GFLOPs and {MParams:.1f} MParams\n")

    # save the experiment config file, so we can resume or replay later
    with open(os.path.join(cfg.experiment_dir, "config.json"), "w") as f:
        json.dump(cfg, f, cls=NpEncoder, indent=4)

    if cfg.lifelong.algo == "Multitask":

        algo.train()
        # max_tasks: joint training on the first max_tasks tasks only (e.g. pretraining)
        s_fwd, l_fwd = algo.learn_all_tasks(datasets[:n_tasks_run], benchmark, result_summary)
        result_summary["L_fwd"][n_tasks_run - 1] = l_fwd
        result_summary["S_fwd"][n_tasks_run - 1] = s_fwd

        # evalute on all seen tasks at the end if eval.eval is true
        if cfg.eval.eval:
            L = evaluate_loss(cfg, algo, benchmark, datasets[:n_tasks_run])
            S = evaluate_success(
                cfg=cfg,
                algo=algo,
                benchmark=benchmark,
                task_ids=list(range(n_tasks_run * gsz)),
                result_summary=result_summary if cfg.eval.save_sim_states else None,
            )

            result_summary["L_conf_mat"][n_tasks_run - 1][: len(L)] = L
            result_summary["S_conf_mat"][n_tasks_run - 1][: len(S)] = S
            result_summary["n_tasks_evaluated"] = n_tasks_run

            if cfg.use_wandb:
                wandb.run.summary["success_confusion_matrix"] = result_summary[
                    "S_conf_mat"
                ]
                wandb.run.summary["loss_confusion_matrix"] = result_summary[
                    "L_conf_mat"
                ]
                wandb.run.summary["fwd_transfer_success"] = result_summary["S_fwd"]
                wandb.run.summary["fwd_transfer_loss"] = result_summary["L_fwd"]
                wandb.run.summary.update()

            print(("[All task loss ] " + " %4.2f |" * len(L)) % tuple(L))
            print(("[All task succ.] " + " %4.2f |" * len(S)) % tuple(S))

            torch.save(result_summary, os.path.join(cfg.experiment_dir, f"result.pt"))
            save_report(cfg.experiment_dir)
    else:
        # eval.final_only: no evaluation after the single tasks, one evaluation of all tasks after
        # the last one (only the last row of the confusion matrices is filled)
        final_only = bool(cfg.eval.get("final_only", False))
        if final_only:
            # with pretrain_n_tasks the pretrained row is filled above, the final evaluation fills the last row
            assert gsz == 1, "[error] eval.final_only needs task_group_size 1"
        for i in range(n_tasks_done, n_tasks_run):
            print(f"[info] start training on task {i}")
            algo.train()

            t0 = time.time()
            s_fwd, l_fwd = algo.learn_one_task(
                datasets[i], i, benchmark, result_summary
            )
            result_summary["S_fwd"][i] = s_fwd
            result_summary["L_fwd"][i] = l_fwd
            t1 = time.time()

            result_summary["n_tasks_trained"] = i + 1
            if final_only:
                # resume continues after this task (the checkpoint is saved by learn_one_task)
                torch.save(result_summary, result_file)
                print(f"[info] train time (min) {(t1-t0)/60:.1f}, no evaluation (eval.final_only)")

            # evalute on all seen tasks at the end of learning each task
            if cfg.eval.eval and not final_only:
                L = evaluate_loss(cfg, algo, benchmark, datasets[: i + 1])
                t2 = time.time()
                S = evaluate_success(
                    cfg=cfg,
                    algo=algo,
                    benchmark=benchmark,
                    task_ids=list(range((i + 1) * gsz)),
                    result_summary=result_summary if cfg.eval.save_sim_states else None,
                )
                t3 = time.time()
                result_summary["L_conf_mat"][i][: i + 1] = L
                result_summary["S_conf_mat"][i][: i + 1] = S

                if cfg.use_wandb:
                    wandb.run.summary["success_confusion_matrix"] = result_summary[
                        "S_conf_mat"
                    ]
                    wandb.run.summary["loss_confusion_matrix"] = result_summary[
                        "L_conf_mat"
                    ]
                    wandb.run.summary["fwd_transfer_success"] = result_summary["S_fwd"]
                    wandb.run.summary["fwd_transfer_loss"] = result_summary["L_fwd"]
                    wandb.run.summary.update()

                print(
                    f"[info] train time (min) {(t1-t0)/60:.1f} "
                    + f"eval loss time {(t2-t1)/60:.1f} "
                    + f"eval success time {(t3-t2)/60:.1f}"
                )
                print(("[Task %2d loss ] " + " %4.2f |" * (i + 1)) % (i, *L))
                print(("[Task %2d succ.] " + " %4.2f |" * (i + 1)) % (i, *S))
                result_summary["n_tasks_evaluated"] = i + 1
                torch.save(
                    result_summary, os.path.join(cfg.experiment_dir, f"result.pt")
                )
                save_report(cfg.experiment_dir, generic=n_pretrain == 0)

            # resume only needs the checkpoint of the last finished task
            previous_checkpoint = os.path.join(cfg.experiment_dir, f"task{i - 1}_model.pth")
            if not cfg.train.keep_all_checkpoints and os.path.exists(previous_checkpoint):
                os.remove(previous_checkpoint)

        if final_only and cfg.eval.eval and int(result_summary.get("n_tasks_evaluated", 0)) < n_tasks_run:
            # all tasks trained (also when resuming a run whose final evaluation was interrupted:
            # the last checkpoint is loaded above)
            i = n_tasks_run - 1
            # training is over: free the optimizer state, gradients and cached blocks before the rollouts (sl10p_oracle
            # ran out of GPU memory at its final evaluation next to another run's training, 2026-12-12)
            if getattr(algo, "optimizer", None) is not None:
                algo.optimizer.state.clear()
            algo.policy.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            # LIBERO_HANG_DUMP_MIN=<min>: stack traces of all threads every <min> minutes (diagnosing hung evaluations)
            if os.environ.get("LIBERO_HANG_DUMP_MIN"):
                dump_stacks_every(60 * float(os.environ["LIBERO_HANG_DUMP_MIN"]))
            t0 = time.time()
            L = evaluate_loss(cfg, algo, benchmark, datasets[: i + 1])
            S = evaluate_success(
                cfg=cfg,
                algo=algo,
                benchmark=benchmark,
                task_ids=list(range(i + 1)),
                result_summary=result_summary if cfg.eval.save_sim_states else None,
            )
            result_summary["L_conf_mat"][i][: i + 1] = L
            result_summary["S_conf_mat"][i][: i + 1] = S
            result_summary["final_success"] = float(np.mean(S))
            result_summary["n_tasks_evaluated"] = i + 1
            torch.save(result_summary, result_file)
            print(f"[info] final evaluation time (min) {(time.time()-t0)/60:.1f}")
            print(("[Final loss ] " + " %4.2f |" * (i + 1)) % tuple(L))
            print(("[Final succ.] " + " %4.2f |" * (i + 1)) % tuple(S))
            print(f"[info] final success rate (mean over all {i + 1} tasks): {np.mean(S):.3f}")

    print("[info] finished learning\n")
    if cfg.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    # Set the multiprocessing start method to 'spawn'
    if multiprocessing.get_start_method(allow_none=True) != "spawn":  
        multiprocessing.set_start_method("spawn", force=True)
    main()
