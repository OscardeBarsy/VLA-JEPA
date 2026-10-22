#!/usr/bin/env python3
"""Compare SmolVLA and VLA-JEPA inference on one NVIDIA GPU (default: cuda:0).

SETUP (Linux or WSL2, Python 3.12+, Git and an NVIDIA driver):
    python3.12 -m venv .venv
    source .venv/bin/activate
    python compare_vla_4080s.py --print-install
Run the two pip commands printed above, then:
    python compare_vla_4080s.py --runs 100

The first run downloads several GB of public weights and needs substantial free
host RAM as well as disk space. Each model runs in a fresh, sequential process.
The script never connects to a robot. It measures synthetic-input inference,
NOT task success, training performance, or a controlled architecture ablation.

Timing: preallocated CPU observations -> saved preprocessing (incl. tokenization)
-> a freshly predicted action chunk -> saved postprocessing -> CPU actions.
CUDA is synchronized around each measurement. Loading, downloads, input creation,
warmup and output validation are excluded. No select_action() queue-cache timing.
BF16 autocast is used; upstream mixed BF16/FP32 parameter storage is preserved.
VLA-JEPA's training-only video encoder/predictor are omitted, not its policy head.

Native checkpoint workloads are retained: different views, resolutions, state /
action dimensions, chunk lengths and denoising steps. These are recorded in JSON.
Action vectors/second is amortized throughput, NOT a closed-loop control rate.
Memory is PyTorch allocated/reserved CUDA memory, not total board usage.

Source/API audit: 2026-10-22. No GPU timings are bundled or claimed.
https://huggingface.co/docs/lerobot/en/vla_jepa
https://huggingface.co/docs/lerobot/en/smolvla
https://github.com/huggingface/lerobot
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback


LEROBOT_COMMIT = "f9e9d739ea7055b282ea1b165e8785412a674693"
DEFAULTS = {
    "smolvla": ("lerobot/smolvla_base", "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"),
    "vla_jepa": ("lerobot/VLA-JEPA-LIBERO", "735d9f692981e286ade093b5046627eda876e5d0"),
}
GIB = 1024**3


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def percentile(values, percent):
    """Linear interpolation, equivalent to NumPy's default percentile method."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize_latency(latencies_ms, batch_size, chunk_size):
    mean = statistics.mean(latencies_ms)
    return {
        "mean_ms": mean,
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
        "min_ms": min(latencies_ms),
        "max_ms": max(latencies_ms),
        "batch_calls_per_s": 1000 / mean,
        "chunks_per_s": batch_size * 1000 / mean,
        "action_vectors_per_s": batch_size * chunk_size * 1000 / mean,
    }



def check_loaded_keys(model_name, missing, unexpected):
    allowed_prefixes = (
        "model.video_encoder.",
        "model.video_predictor.",
    ) if model_name == "vla_jepa" else ()

    # Additional Qwen key observed in the VLA-JEPA checkpoint.
    # Allow only after verifying it is redundant for inference.
    allowed_exact = (
        {"model.qwen.model.model.language_model.embed_tokens.weight"}
        if model_name == "vla_jepa" else set()
    )

    bad = [
        key for key in unexpected
        if key not in allowed_exact
        and not key.startswith(allowed_prefixes)
    ]

    if missing or bad:
        raise RuntimeError(
            "Checkpoint does not fully match the inference policy. "
            f"Missing: {sorted(missing)[:12]}; "
            f"unexpected: {sorted(bad)[:12]}"
        )

    if unexpected:
        print(f"Ignored checkpoint keys: {sorted(unexpected)}", flush=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def package_versions():
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("torch", "torchvision", "lerobot", "transformers", "safetensors", "huggingface-hub"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    direct = importlib.metadata.distribution("lerobot").read_text("direct_url.json")
    if direct:
        result["lerobot_installed_commit"] = json.loads(direct).get("vcs_info", {}).get("commit_id")
    return result


def benchmark(model_name, args):
    # Imports stay inside the child so --help and --print-install need no packages.
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors.torch import load_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check nvidia-smi and install the CUDA PyTorch wheel.")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA device, for example --device cuda:0.")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This script requires BF16 CUDA support (RTX 4080 / 4080 SUPER supports it).")

    if model_name == "smolvla":
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig as Config
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Policy
        import lerobot.policies.smolvla.processor_smolvla  # register serialized processor names
    else:
        from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig as Config
        from lerobot.policies.vla_jepa.modeling_vla_jepa import VLAJEPAPolicy as Policy
        import lerobot.policies.vla_jepa.processor_vla_jepa
    from lerobot.policies.factory import make_pre_post_processors

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    # Same AMP/TF32 settings for both; leave the model's attention implementation intact.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False

    repo = getattr(args, model_name + "_model")
    requested_revision = getattr(args, model_name + "_revision")
    local = Path(repo).is_dir()
    if local:
        revision = None
    elif requested_revision:
        revision = HfApi().model_info(repo, revision=requested_revision).sha
    elif repo == DEFAULTS[model_name][0]:
        revision = DEFAULTS[model_name][1]
    else:
        revision = HfApi().model_info(repo).sha

    props = torch.cuda.get_device_properties(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    print(f"Loading {repo} ({revision or 'local directory'}) on CPU first.", flush=True)
    load_start = time.perf_counter()
    config = Config.from_pretrained(repo, revision=revision, cli_overrides=["--device=cpu"])
    if config.type != model_name:
        raise ValueError(f"Expected {model_name}, checkpoint contains {config.type}")
    if model_name == "vla_jepa":
        config.enable_world_model = False
        config.dtype = torch.bfloat16

    # CPU loading prevents a second full checkpoint copy occupying the 16 GB GPU.
    # Use the same safetensors loader as LeRobot, but CHECK every missing/unexpected
    # key instead of silently accepting a partially loaded checkpoint.
    policy = Policy(config)
    weights = str(Path(repo) / "model.safetensors") if local else hf_hub_download(
        repo, "model.safetensors", revision=revision
    )
    missing, unexpected = load_model(policy, weights, strict=False, device="cpu")
    print("Qwen-related model keys:")
    for key in policy.state_dict():
        if "embed_tokens" in key or "lm_head" in key:
            print(key, policy.state_dict()[key].shape)
    check_loaded_keys(model_name, missing, unexpected)
    config.device = str(device)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=repo,
        pretrained_revision=revision,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - load_start

    # Synthetic inputs use EACH checkpoint's expected features. They are generated
    # once on CPU, outside timing. Native layouts deliberately remain unchanged.
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    raw = {"task": [args.task] * args.batch_size}
    input_shapes = {}
    for key, feature in config.input_features.items():
        shape = (args.batch_size, *feature.shape)
        input_shapes[key] = list(shape)
        if feature.type.value == "VISUAL":
            raw[key] = torch.rand(shape, generator=generator, dtype=torch.float32)
        else:
            raw[key] = torch.zeros(shape, dtype=torch.float32)

    def infer():
        batch = pre(dict(raw))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # Always compute a NEW chunk; select_action would usually return cached actions.
            actions = policy.predict_action_chunk(batch)
        return post(actions).to("cpu")

    def validate(actions):
        expected = (args.batch_size, config.chunk_size, config.action_feature.shape[0])
        if tuple(actions.shape) != expected:
            raise RuntimeError(f"Unexpected action shape: {tuple(actions.shape)}; expected {expected}")
        if not torch.isfinite(actions).all().item():
            raise RuntimeError("Non-finite actions; aborting this benchmark instead of reporting a speed.")

    print(f"Warming up: {args.warmup} fresh chunks", flush=True)
    latencies = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            actions = infer()
            validate(actions)
            del actions
        torch.cuda.synchronize(device)
        setup_peak_gib = torch.cuda.max_memory_allocated(device) / GIB
        torch.cuda.reset_peak_memory_stats(device)
        for index in range(args.runs):
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            actions = infer()
            torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - started) * 1000)
            validate(actions)  # validation is intentionally outside timing
            action_shape = list(actions.shape)
            del actions
            if (index + 1) % 20 == 0:
                print(f"Measured {index + 1}/{args.runs} chunks", flush=True)

    dtypes = Counter()
    for parameter in policy.parameters():
        dtypes[str(parameter.dtype)] += parameter.numel()
    result = {
        "model": model_name,
        "status": "ok",
        "checkpoint": repo,
        "checkpoint_revision": revision,
        "gpu": props.name,
        "gpu_total_gib": total_bytes / GIB,
        "gpu_free_before_load_gib": free_bytes / GIB,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "batch_size": args.batch_size,
        "runs": args.runs,
        "warmup": args.warmup,
        "seed": args.seed,
        "task": args.task,
        "precision": "BF16 autocast; native mixed parameter dtypes",
        "parameter_counts_by_dtype": dict(dtypes),
        "parameters_loaded": sum(dtypes.values()),
        "input_shapes": input_shapes,
        "camera_count": len(config.image_features),
        "policy_resize_setting": getattr(config, "resize_images_to", None)
        if model_name == "vla_jepa" else getattr(config, "resize_imgs_with_padding", None),
        "action_shape": action_shape,
        "chunk_size": action_shape[1],
        "action_dim": action_shape[2],
        "denoising_steps": getattr(config, "num_inference_timesteps", None)
        if model_name == "vla_jepa" else config.num_steps,
        "world_model_loaded": bool(getattr(config, "enable_world_model", False)),
        "omitted_training_tensor_count": len(unexpected),
        "load_seconds_including_downloads": load_seconds,
        "load_and_warmup_peak_allocated_gib": setup_peak_gib,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / GIB,
        **summarize_latency(latencies, args.batch_size, action_shape[1]),
        "latencies_ms": latencies,
        "software": package_versions(),
        "audited_lerobot_commit": LEROBOT_COMMIT,
        "measurement": "CPU observations through preprocessing, fresh chunk prediction, postprocessing, CPU actions",
        "limitations": [
            "Synthetic inputs: no task-success or accuracy measurement.",
            "Native workloads differ; this is not an architecture-only comparison.",
            "Amortized action throughput is not the closed-loop control frequency.",
            "CUDA allocator memory excludes driver, display and other-process memory.",
            "Policy checkpoints are pinned; upstream backbone/tokenizer dependencies use their repository defaults.",
        ],
    }
    return result


CSV_FIELDS = [
    "model", "status", "checkpoint", "gpu", "batch_size", "camera_count", "chunk_size",
    "action_dim", "denoising_steps", "mean_ms", "p50_ms", "p95_ms", "batch_calls_per_s",
    "chunks_per_s", "action_vectors_per_s", "peak_allocated_gib", "peak_reserved_gib", "error",
]


def save_summary(directory, results):
    write_json(directory / "results.json", results)
    with (directory / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(DEFAULTS), default=list(DEFAULTS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=positive_int, default=50)
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", default="Pick up the red cube and place it in the bowl.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--print-install", action="store_true", help="Print pinned pip installation commands, then exit")
    for name, (repo, _) in DEFAULTS.items():
        flag = name.replace("_", "-")
        parser.add_argument(f"--{flag}-model", default=repo, help="LeRobot Hub checkpoint or local directory")
        parser.add_argument(f"--{flag}-revision", help="Optional checkpoint branch, tag or commit")
    parser.add_argument("--worker", choices=list(DEFAULTS), help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.print_install:
        print("python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128")
        print('python -m pip install "lerobot[smolvla,vla_jepa] @ git+https://github.com/huggingface/lerobot.git@' + LEROBOT_COMMIT + '"')
        return 0
    if sys.version_info < (3, 12):
        parser.error("The pinned LeRobot version requires Python 3.12 or later.")
    if args.worker:
        if args.worker_output is None:
            parser.error("--worker-output is required for an internal worker")
        try:
            result = benchmark(args.worker, args)
        except Exception as exc:
            result = {"model": args.worker, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
            traceback.print_exc()
        write_json(args.worker_output, result)
        return 0 if result["status"] == "ok" else 1

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = args.output_dir or Path(f"{args.models}_results_{stamp}")
    # Refuse to mix new measurements with a previous run.
    directory.mkdir(parents=True, exist_ok=False)
    directory = directory.resolve()
    print("Synthetic inference benchmark; native checkpoint workloads; BF16 autocast.", flush=True)
    print("Fresh action chunks, including preprocessing and CPU output. No robot connection.", flush=True)
    print(f"Results: {directory}", flush=True)
    results = []
    for name in dict.fromkeys(args.models):
        output = directory / f"{name}.json"
        logfile = directory / f"{name}.log"
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                   "--worker", name, "--worker-output", str(output)]
        print(f"Running {name}; first-time downloads may take several minutes. Log: {logfile}", flush=True)
        env = dict(os.environ, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
        with logfile.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        if output.exists():
            result = json.loads(output.read_text(encoding="utf-8"))
        else:
            result = {"model": name, "status": "error", "error": f"Worker exited {completed.returncode}; see {logfile}"}
        if completed.returncode and result["status"] == "ok":
            result = {"model": name, "status": "error", "error": f"Worker exited {completed.returncode} after writing; see {logfile}"}
        results.append(result)
        save_summary(directory, results)
        if result["status"] == "ok":
            print(f"{name}: p50={result['p50_ms']:.1f} ms, p95={result['p95_ms']:.1f} ms; "
                  f"{result['camera_count']} views; {result['chunk_size']} actions/chunk; "
                  f"peak allocated={result['peak_allocated_gib']:.2f} GiB", flush=True)
        else:
            print(f"{name} FAILED: {result['error']}", flush=True)
    print(f"Saved results.json and results.csv in {directory}")
    print("Compare latency WITH views, chunk length and denoising steps; these are different native workloads.")
    return int(any(item["status"] != "ok" for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
