
import modal

# Create Modal application
app = modal.App("gdn-l4-smoke-test")

# CUDA + Python environment
image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.2-devel-ubuntu24.04",
        add_python="3.12",
    )
    .entrypoint([])
    .pip_install("torch==2.14.0")
)

# Request NVIDIA L4 GPU
@app.function(
    gpu="L4",
    image=image,
    timeout=600,
)
def test_l4():
    import torch
    import subprocess

    print("===== GPU INFORMATION =====")
    subprocess.run(["nvidia-smi"], check=True)

    print("\n===== PYTORCH INFORMATION =====")
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    assert torch.cuda.is_available()

    device = torch.cuda.get_device_properties(0)

    print("GPU:", device.name)
    print(
        "VRAM:",
        round(device.total_memory / 1024**3, 2),
        "GB"
    )

    assert "L4" in device.name

    print("\n===== GPU COMPUTATION TEST =====")

    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, 4096, device="cuda")

    c = torch.matmul(a, b)

    torch.cuda.synchronize()

    print("Output shape:", c.shape)

    print(
        "Allocated memory:",
        round(torch.cuda.memory_allocated() / 1024**3, 3),
        "GB"
    )

    print("\nL4 GPU TEST PASSED")


@app.local_entrypoint()
def main():
    test_l4.remote()
