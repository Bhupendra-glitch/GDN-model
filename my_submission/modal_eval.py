"""Modal L4 (24 GB VRAM) runner for GDN-model evaluation and profiling.

Usage examples:
    modal run my_submission/modal_eval.py --mode baseline
    modal run my_submission/modal_eval.py --mode profile
    modal run my_submission/modal_eval.py --mode eval --slots gated_rmsnorm --kernels-only --quick
    modal run my_submission/modal_eval.py --mode eval --e2e-only --quick
    modal run my_submission/modal_eval.py --mode eval
    modal run my_submission/modal_eval.py --mode preflight
    modal run my_submission/modal_eval.py --mode validate
    modal run my_submission/modal_eval.py --mode benchmark
    modal run my_submission/modal_eval.py --mode memory
    modal run my_submission/modal_eval.py --mode e2e-validate
"""
import json
import os
import subprocess
import sys

import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.l4_pipeline import inspect_model_directory, raise_for_command_failure

MODEL_DIR = "/hf_cache/qwen35-0.8b"

app = modal.App("gdn-kernel-challenge")

volume = modal.Volume.from_name("gdn-qwen35-08b-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch==2.5.1", "triton==3.1.0", "safetensors", "huggingface_hub")
    .add_local_dir(
        REPO_ROOT,
        "/root/work",
        ignore=[
            ".git",
            ".git/**",
            "**/__pycache__",
            "**/.build",
            "lv",
            "lv/**",
            "model",
            "model/**",
            "gdn-env",
            "gdn-env/**",
            "*.pdf",
            "docs",
            "docs/**",
        ],
    )
)


def _ensure_model_downloaded() -> str:
    """Download Qwen/Qwen3.5-0.8B once into the persistent Modal Volume."""
    from huggingface_hub import snapshot_download

    checkpoint = inspect_model_directory(MODEL_DIR)
    if not checkpoint["available"]:
        print(f"Downloading Qwen/Qwen3.5-0.8B to {MODEL_DIR} ...")
        snapshot_download(
            "Qwen/Qwen3.5-0.8B",
            local_dir=MODEL_DIR,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )
        checkpoint = inspect_model_directory(MODEL_DIR)
        if not checkpoint["available"]:
            raise RuntimeError(
                "Qwen3.5-0.8B checkpoint is incomplete after download: "
                f"{checkpoint['error']}; missing shards={checkpoint['missing_shards']}"
            )
        volume.commit()
    return MODEL_DIR


@app.function(
    image=image,
    gpu="L4",
    volumes={"/hf_cache": volume},
    timeout=1800,
)
def run_remote(
    mode: str = "eval",
    submission: str = "my_submission",
    slots: str = "",
    kernels_only: bool = False,
    e2e_only: bool = False,
    quick: bool = False,
) -> dict:
    model_dir = _ensure_model_downloaded()
    env = os.environ.copy()
    env["GDN_MODEL_PATH"] = model_dir
    env["PYTHONUNBUFFERED"] = "1"

    out_path = "/tmp/score.json"
    if os.path.exists(out_path):
        os.remove(out_path)
    report_path = None
    report_name = None

    if mode == "baseline":
        cmd = [sys.executable, "evaluate.py", "--baseline", "--out", out_path]
        if slots:
            cmd += ["--slots", slots]
        if kernels_only:
            cmd.append("--kernels-only")
        if e2e_only:
            cmd.append("--e2e-only")
        if quick:
            cmd.append("--quick")
    elif mode == "profile":
        cmd = [sys.executable, "profile_slots.py"]
        if submission and submission != "baseline":
            cmd.append(submission)
    elif mode == "eval":
        cmd = [sys.executable, "evaluate.py", submission, "--out", out_path]
        if slots:
            cmd += ["--slots", slots]
        if kernels_only:
            cmd.append("--kernels-only")
        if e2e_only:
            cmd.append("--e2e-only")
        if quick:
            cmd.append("--quick")
    elif mode == "preflight":
        report_name = "l4_environment.json"
        report_path = f"/tmp/{report_name}"
        cmd = [sys.executable, "scripts/l4_preflight.py", "--out", report_path]
    elif mode == "validate":
        report_name = "l4_kernel_validation.json"
        report_path = f"/tmp/{report_name}"
        cmd = [sys.executable, "scripts/validate_l4_kernels.py", "--submission", submission, "--out", report_path]
    elif mode == "benchmark":
        report_name = "l4_kernel_benchmark.json"
        report_path = f"/tmp/{report_name}"
        cmd = [
            sys.executable,
            "scripts/benchmark_l4_kernels.py",
            "--submission",
            submission,
            "--out",
            report_path,
        ]
        if quick:
            cmd.append("--quick")
    elif mode == "memory":
        report_name = "gdn_prefill_memory_lifetime.json"
        report_path = f"/tmp/{report_name}"
        cmd = [
            sys.executable,
            "scripts/benchmark_gdn_memory_lifetime.py",
            "--out",
            report_path,
        ]
        if quick:
            cmd.append("--quick")
    elif mode == "e2e-validate":
        report_name = "backbone_e2e_correctness.json"
        report_path = f"/tmp/{report_name}"
        cmd = [
            sys.executable,
            "scripts/validate_backbone_e2e.py",
            "--submission",
            submission,
            "--out",
            report_path,
        ]
    else:
        raise ValueError(
            f"Unknown mode: {mode}. Expected baseline, profile, eval, preflight, validate, benchmark, "
            "memory, or e2e-validate."
        )

    print("Running on Modal L4:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd="/root/work", env=env)
    report_modes = ("preflight", "validate", "benchmark", "memory", "e2e-validate")
    if proc.returncode != 0 and mode not in report_modes:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}")

    score = None
    report = None
    if mode in ("baseline", "eval"):
        if not os.path.isfile(out_path):
            raise RuntimeError(f"Evaluation completed without creating the report at {out_path}")
        with open(out_path) as f:
            score = json.load(f)
    elif mode in report_modes:
        if not os.path.isfile(report_path):
            raise RuntimeError(f"{mode} completed without creating the report at {report_path}")
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
    return {"returncode": proc.returncode, "score": score, "report": report, "report_name": report_name}


@app.local_entrypoint()
def main(
    mode: str = "eval",
    submission: str = "my_submission",
    slots: str = "",
    kernels_only: bool = False,
    e2e_only: bool = False,
    quick: bool = False,
    out: str = "",
):
    res = run_remote.remote(
        mode=mode,
        submission=submission,
        slots=slots,
        kernels_only=kernels_only,
        e2e_only=e2e_only,
        quick=quick,
    )
    if res.get("score") is not None:
        if out:
            out_file = out
        elif mode == "baseline":
            out_file = os.path.join(REPO_ROOT, "my_submission", "baseline_l4.json")
        else:
            out_file = os.path.join(REPO_ROOT, submission, "score_l4.json")
        with open(out_file, "w") as f:
            json.dump(res["score"], f, indent=2)
        print(f"Saved Modal L4 report to {out_file}")
    if res.get("report") is not None:
        reports_dir = os.path.join(REPO_ROOT, "my_submission", "reports")
        os.makedirs(reports_dir, exist_ok=True)
        out_file = out or os.path.join(reports_dir, res["report_name"])
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(res["report"], f, indent=2)
            f.write("\n")
        print(f"Saved Modal L4 report to {out_file}")
    raise_for_command_failure(mode, res.get("returncode", 0))
