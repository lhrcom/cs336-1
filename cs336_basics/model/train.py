import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from cs336_basics.model.config import Config, parse_args, build_model, get_device
from cs336_basics.model.loss_func import cross_entropy
from cs336_basics.model.optim_adamw import AdamW
from cs336_basics.model.grad_clipping import gradient_clipping
from cs336_basics.model.loaddata import data_loading
from cs336_basics.model.checkpoint import checkpointing
from cs336_basics.model.lr_schedule import learning_rate_schedule
from cs336_basics.model.experiment_log import ExperimentLogger, collect_meta, make_run_name
from cs336_basics.paths import require


def compute_grad_norm(model, device):
    total = torch.zeros((), device=device)
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.detach().pow(2).sum()
    return total.sqrt().item()


def make_eval_starts(num_tokens, context_length, max_windows=None):
    """验证集切成互不重叠的窗口，返回每个窗口的起点。
    max_windows=None:全部窗口（完整验证集）；否则等间隔取 max_windows 个（固定子集）"""
    num_windows = (num_tokens - 1) // context_length      # 目标要多看 1 个 token
    starts = np.arange(num_windows) * context_length
    if max_windows is not None and max_windows < num_windows:
        idx = np.linspace(0, num_windows - 1, max_windows).astype(np.int64)
        starts = starts[idx]
    return starts


@torch.no_grad()
def evaluate_loss(model, val_data, starts, context_length, batch_size, device):
    """在给定窗口上算逐 token 平均的验证 loss"""
    offsets = np.arange(context_length + 1)
    model.eval()
    total_loss = torch.zeros((), device=device)
    total_tokens = 0
    for i in range(0, len(starts), batch_size):
        s = starts[i : i + batch_size]
        chunk = np.asarray(val_data[s[:, None] + offsets[None, :]], dtype=np.int64)   # (n, T+1)
        chunk = torch.from_numpy(chunk).to(device)
        x, y = chunk[:, :-1], chunk[:, 1:]
        n_tok = y.numel()
        total_loss += cross_entropy(model(x), y) * n_tok    # 按 token 数加权
        total_tokens += n_tok
    model.train()
    return (total_loss / total_tokens).item()


def train(cfg: Config):
    device = get_device()

    print(f"train_path: {cfg.train_path}\nval_path:   {cfg.val_path}")
    train_data = np.load(require(cfg.train_path), mmap_mode="r")
    val_data = np.load(require(cfg.val_path), mmap_mode="r")

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    # TF32
    torch.set_float32_matmul_precision('high')
    raw_model = build_model(cfg, device).to(device)   # 注意力层建在 CPU 上，统一搬到 device
    model = torch.compile(raw_model)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)

    if cfg.resume and not cfg.run_name:
        raise ValueError("--resume 1 需要同时指定 --run_name(要续训哪个 run),否则会新建一个 run 目录")
    run_name = cfg.run_name or make_run_name(cfg)
    logger = ExperimentLogger(cfg, run_name)
    meta = collect_meta(cfg, raw_model, device, compiled=True)
    logger.write_meta(meta)
    flops_per_step = meta["flops_per_step"]
    gpu_peak_tflops = meta["gpu_peak_tflops"]
    ckpt_path = cfg.ckpt_path or str(logger.run_dir / "model.pt")
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    ckpt = checkpointing()

    # 续训：恢复模型、优化器、随机数状态和已用训练时间
    start_step = 0
    elapsed_offset = 0.0
    if cfg.resume and Path(ckpt_path).exists():
        start_step, extra = ckpt.load_checkpoint(ckpt_path, model, optimizer, map_location=device, return_extra=True)
        if "np_rng" in extra:
            rng.bit_generator.state = extra["np_rng"]
        if "torch_rng" in extra:
            torch.set_rng_state(extra["torch_rng"].cpu())
        if "cuda_rng" in extra and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in extra["cuda_rng"]])
        elapsed_offset = extra.get("train_elapsed", 0.0)
        logger.truncate_from(start_step)    # 去掉最后一个 checkpoint 之后的旧记录，避免重复
        print(f"resumed from {ckpt_path} at step {start_step}")
    elif cfg.resume:
        print(f"no checkpoint at {ckpt_path}, training from scratch")

    # 固定的评估窗口：训练开始前算一次，之后每次评估都用同一批数据
    subset_starts = make_eval_starts(len(val_data), cfg.context_length, cfg.eval_windows)
    full_starts = make_eval_starts(len(val_data), cfg.context_length)

    tokens_per_step = cfg.batch_size * cfg.context_length

    # 计时：wallclock 扣掉评估花的时间
    start_time = time.perf_counter()
    eval_time_total = 0.0

    def train_elapsed():
        return elapsed_offset + time.perf_counter() - start_time - eval_time_total

    # 吞吐量统计区间（跳过前 perf_warmup_steps 步以剔除 torch.compile 编译与预热开销）
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    perf_warmup_steps = 5
    warmup_end_step = start_step + perf_warmup_steps
    steady_steps = 0
    steady_time = 0.0
    interval_start = time.perf_counter()
    steps_in_interval = 0
    
    # x, y = data_loading(train_data, cfg.batch_size, cfg.context_length, device, rng=rng)

    for step in range(start_step, cfg.max_iters):
        x, y = data_loading(train_data, cfg.batch_size, cfg.context_length, device, rng=rng)
        lr = learning_rate_schedule(step, cfg.max_learning_rate, cfg.min_learning_rate, cfg.warmup_iters, cfg.max_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        loss = cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()

        is_log_step = step % cfg.log_interval == 0 or step == cfg.max_iters - 1
        if is_log_step:
            grad_norm = compute_grad_norm(model, device)   # 裁剪前的范数，只在记录时算
        gradient_clipping(model.parameters(), cfg.max_l2_norm)
        optimizer.step()
        steps_in_interval += 1

        # 训练指标
        if is_log_step:
            loss_val = loss.item()     # .item() 会等 GPU 算完，之后读时间才准（无需额外 synchronize）
            interval_time = time.perf_counter() - interval_start
            step_time_sec = interval_time / steps_in_interval
            record = {
                "step": step,
                "wallclock": train_elapsed(),
                "tokens_seen": (step + 1) * tokens_per_step,
                "train_loss": loss_val,
                "lr": lr,
                "grad_norm": grad_norm,
                "step_time_ms": step_time_sec * 1000.0,
                "tokens_per_sec": tokens_per_step / step_time_sec,
            }
            if gpu_peak_tflops is not None:
                record["mfu"] = (flops_per_step / step_time_sec) / (gpu_peak_tflops * 1e12)
            if device.type == "cuda":
                record["peak_mem_allocated_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                record["peak_mem_reserved_mb"] = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
            elif device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
                record["mem_allocated_mb"] = torch.mps.current_allocated_memory() / (1024 ** 2)
            if step >= warmup_end_step:
                steady_steps += steps_in_interval
                steady_time += interval_time
            logger.log(record)
            interval_start = time.perf_counter()
            steps_in_interval = 0

        # 预热/编译结束边界：重置统计起点，使后续稳态指标完全不含 compile 耗时
        if step == warmup_end_step - 1:
            if not is_log_step:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elif device.type == "mps" and hasattr(torch.mps, "synchronize"):
                    torch.mps.synchronize()
            interval_start = time.perf_counter()
            steps_in_interval = 0

        # 定期评估：固定子集
        if step % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
            eval_start = time.perf_counter()
            val_loss = evaluate_loss(model, val_data, subset_starts, cfg.context_length, cfg.eval_batch_size, device)
            eval_time = time.perf_counter() - eval_start
            eval_time_total += eval_time
            logger.log({
                "step": step,
                "wallclock": train_elapsed(),
                "val_loss": val_loss,
                "val_ppl": math.exp(val_loss),
                "eval_time": eval_time,
            })
            # 评估打断了吞吐量统计区间，重新开始
            interval_start = time.perf_counter()
            steps_in_interval = 0

        if (step + 1) % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
            extra = {
                "np_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "train_elapsed": train_elapsed(),
                "config": asdict(cfg),      # decode.py 靠它重建同样结构的模型
            }
            if torch.cuda.is_available():
                extra["cuda_rng"] = torch.cuda.get_rng_state_all()
            # iteration 存“已完成的步数”= step+1，续训从这一步开始
            # 先写临时文件再改名：保存到一半被打断时，旧的 checkpoint 不会损坏
            tmp_path = ckpt_path + ".tmp"
            ckpt.save_checkpoint(model, optimizer, step + 1, tmp_path, extra=extra)
            os.replace(tmp_path, ckpt_path)

    # 最终评估：完整验证集（报告里用这个数）+ 稳态性能与全局显存峰值汇总
    final_val_loss = evaluate_loss(model, val_data, full_starts, cfg.context_length, cfg.eval_batch_size, device)
    final_record = {
        "step": cfg.max_iters,
        "wallclock": train_elapsed(),
        "final_val_loss": final_val_loss,
        "final_val_ppl": math.exp(final_val_loss),
        "final_val_tokens": len(full_starts) * cfg.context_length,
    }
    if steady_steps > 0 and steady_time > 0:
        steady_step_sec = steady_time / steady_steps
        final_record["steady_step_time_ms"] = steady_step_sec * 1000.0
        final_record["steady_tokens_per_sec"] = tokens_per_step / steady_step_sec
        if gpu_peak_tflops is not None:
            final_record["steady_mfu"] = (flops_per_step / steady_step_sec) / (gpu_peak_tflops * 1e12)
    if device.type == "cuda":
        final_record["peak_mem_allocated_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        final_record["peak_mem_reserved_mb"] = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    logger.log(final_record)
    logger.finish()


if __name__ == "__main__":
    train(parse_args())
