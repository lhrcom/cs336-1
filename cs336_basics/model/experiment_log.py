import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch


# 常见 NVIDIA GPU 理论峰值算力 (TFLOPS，不含稀疏性)
_GPU_PEAK_TFLOPS = {
    "H200":  {"bf16": 989.0, "fp16": 989.0, "tf32": 494.5, "fp32": 67.0},
    "H100":  {"bf16": 989.0, "fp16": 989.0, "tf32": 494.5, "fp32": 67.0},
    "A100":  {"bf16": 312.0, "fp16": 312.0, "tf32": 156.0, "fp32": 19.5},
    "A800":  {"bf16": 312.0, "fp16": 312.0, "tf32": 156.0, "fp32": 19.5},
    "L40S":  {"bf16": 362.0, "fp16": 362.0, "tf32": 181.0, "fp32": 91.6},
    "L40":   {"bf16": 181.0, "fp16": 181.0, "tf32": 90.5,  "fp32": 90.5},
    "4090":  {"bf16": 165.2, "fp16": 165.2, "tf32": 82.6,  "fp32": 82.6},
    "5090":  {"bf16": 209.5, "fp16": 209.5, "tf32": 104.8, "fp32": 104.8},
    "3090":  {"bf16": 71.0,  "fp16": 71.0,  "tf32": 35.6,  "fp32": 35.6},
    "A6000": {"bf16": 154.8, "fp16": 154.8, "tf32": 77.4,  "fp32": 38.7},
    "V100":  {"bf16": 125.0, "fp16": 125.0, "tf32": 15.7,  "fp32": 15.7},
    "T4":    {"bf16": 65.0,  "fp16": 65.0,  "tf32": 8.1,   "fp32": 8.1},
}


def get_git_info(cwd: Path | None = None) -> tuple[str | None, bool | None]:
    """返回 (短 commit hash, 工作区是否有未提交改动)；不在 git 仓库中时返回 (None, None)。"""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd, stderr=subprocess.DEVNULL, text=True,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd, stderr=subprocess.DEVNULL, text=True,
        ).strip())
        return commit, dirty
    except Exception:
        return None, None


def compute_flops_per_step(cfg) -> int:
    """精确估算单步训练（前向 + 反向 ≈ 3× 前向）的矩阵乘 FLOPs。
    前向单序列：2*T * (L * (4*d^2 + 2*T*d + 3*d*d_ff) + d*V)
    """
    B = cfg.batch_size
    T = cfg.context_length
    L = cfg.num_layers
    d = cfg.d_model
    d_ff = cfg.d_ff
    V = cfg.vocab_size
    fwd_per_seq = 2 * T * (L * (4 * d * d + 2 * T * d + 3 * d * d_ff) + d * V)
    return 3 * B * fwd_per_seq


def estimate_gpu_peak_tflops(gpu_name: str | None, precision: str) -> float | None:
    """根据 GPU 型号与计算精度估算单卡理论峰值 TFLOPS；可用 CS336_GPU_PEAK_TFLOPS 覆盖。"""
    env_override = os.environ.get("CS336_GPU_PEAK_TFLOPS")
    if env_override:
        try:
            return float(env_override)
        except ValueError:
            pass
    if not gpu_name:
        return None
    upper = gpu_name.upper()
    for key, table in _GPU_PEAK_TFLOPS.items():
        if key in upper:
            return table.get(precision)
    return None


def collect_meta(cfg, model: torch.nn.Module, device: torch.device, compiled: bool) -> dict:
    """收集单次 run 的硬件、软件、git 与模型规模元数据，供后续 Triton/分布式基线对比。"""
    git_commit, git_dirty = get_git_info(Path(__file__).resolve().parents[2])

    num_params = sum(p.numel() for p in model.parameters())
    embed_params = sum(
        p.numel() for name, p in model.named_parameters() if "token_embeddings" in name
    )
    first_param = next(model.parameters(), None)
    dtype_str = str(first_param.dtype).replace("torch.", "") if first_param is not None else "unknown"
    matmul_precision = torch.get_float32_matmul_precision()

    # 计算实际用于 matmul 的精度口径（fp32 + high/medium 在 Ampere+ 上走 TF32）
    if dtype_str == "bfloat16":
        effective_prec = "bf16"
    elif dtype_str == "float16":
        effective_prec = "fp16"
    elif dtype_str == "float32" and matmul_precision in ("high", "medium") and device.type == "cuda":
        effective_prec = "tf32"
    else:
        effective_prec = "fp32"

    gpu_name = None
    gpu_mem_gb = None
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        gpu_name = props.name
        gpu_mem_gb = round(props.total_memory / (1024 ** 3), 2)

    try:
        import triton
        triton_version = getattr(triton, "__version__", "unknown")
    except ImportError:
        triton_version = None

    flops_per_step = compute_flops_per_step(cfg)
    gpu_peak_tflops = estimate_gpu_peak_tflops(gpu_name, effective_prec)

    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_mem_gb": gpu_mem_gb,
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton_version": triton_version,
        "dtype": dtype_str,
        "matmul_precision": matmul_precision,
        "effective_precision": effective_prec,
        "compiled": compiled,
        "num_params": num_params,
        "num_non_embed_params": num_params - embed_params,
        "flops_per_step": flops_per_step,
        "gpu_peak_tflops": gpu_peak_tflops,
    }


def make_run_name(cfg) -> str:
    """能看出关键配置的 run 名字，末尾加时间戳避免重名覆盖。"""
    stamp = time.strftime("%m%d-%H%M%S")
    return f"lr{cfg.max_learning_rate:g}_bs{cfg.batch_size}_ctx{cfg.context_length}_{stamp}"


class ExperimentLogger:
    """每条记录同时：打印到终端、追加到 runs/<run_name>/metrics.jsonl。"""

    def __init__(self, cfg, run_name: str):
        self.run_name = run_name
        self.run_dir = Path(cfg.out_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # 记录实验配置
        with open(self.run_dir / "config.json", "w") as f:
            json.dump(asdict(cfg), f, indent=2)

        self.metrics_file = open(self.run_dir / "metrics.jsonl", "a")

        print(f"run: {run_name}  ->  {self.run_dir}")

    def write_meta(self, meta: dict):
        """写入硬件、软件、git 与模型规模元数据到 runs/<run_name>/meta.json。"""
        with open(self.run_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)

    def truncate_from(self, step: int):
        """续训时调用：删掉 step >= 该值的记录（这些是上次中断前、最后一个 checkpoint 之后的步，会重新跑一遍）。"""
        self.metrics_file.close()
        path = self.run_dir / "metrics.jsonl"
        kept = [line for line in path.read_text().splitlines()
                if line.strip() and json.loads(line).get("step", -1) < step]
        path.write_text("".join(line + "\n" for line in kept))
        self.metrics_file = open(path, "a")

    def log(self, record: dict):
        # 终端
        parts = []
        for k, v in record.items():
            if k == "lr":
                parts.append(f"{k} {v:.2e}")
            elif k == "wallclock" or k.endswith("_time"):
                parts.append(f"{k} {v:.1f}s")
            elif k.endswith("_ms"):
                parts.append(f"{k} {v:.1f}ms")
            elif k.endswith("_mb"):
                parts.append(f"{k} {v:.0f}MB")
            elif k == "mfu" or k.endswith("_mfu"):
                parts.append(f"{k} {v * 100:.2f}%")
            elif "tokens" in k or k.endswith("ppl"):
                parts.append(f"{k} {v:,.0f}")
            elif isinstance(v, float):
                parts.append(f"{k} {v:.4f}")
            else:
                parts.append(f"{k} {v}")
        print(" | ".join(parts))

        # 本地文件：每行一个 JSON，flush 保证中途崩溃也不丢数据
        self.metrics_file.write(json.dumps(record) + "\n")
        self.metrics_file.flush()

    def finish(self):
        self.metrics_file.close()
