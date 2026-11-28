"""Phase 0 / check 0.5: can PyTorch use the GPU, and how fast is it?

Run (on a GPU node):
    srun -p rtx --gres=gpu:2g.48gb:1 --time=00:10:00 python -m src.checks.check_gpu
"""
import platform
import sys
import time

import torch
import torch.nn as nn


def line(title):
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def bench_matmul(device, dtype, n=4096, reps=20):
    """Return TFLOPS of an n x n matrix multiply."""
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    for _ in range(3):  # warm-up
        a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    sec = (time.perf_counter() - t) / reps
    return 2 * n ** 3 / sec / 1e12


def conv_train_step_test():
    """One forward + backward pass through a small conv net on 64x64 RGBA images,
    the same kind of layers our model uses. Proves the GPU kernels work on this card."""
    net = nn.Sequential(
        nn.Conv2d(8, 64, 3, padding=1), nn.InstanceNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, 128, 2, stride=2),
        nn.ConvTranspose2d(128, 64, 2, stride=2),
        nn.Conv2d(64, 4, 1), nn.Tanh(),
    ).cuda()
    x = torch.randn(4, 8, 64, 64, device="cuda")
    y = net(x)
    loss = y.abs().mean()
    loss.backward()
    torch.cuda.synchronize()
    return tuple(y.shape), loss.item()


def main():
    line("Versions")
    print(f"python        : {sys.version.split()[0]}  ({platform.system()})")
    print(f"torch         : {torch.__version__}")
    print(f"torch CUDA    : {torch.version.cuda}")
    print(f"cuDNN         : {torch.backends.cudnn.version()}")

    line("GPU")
    ok = torch.cuda.is_available()
    print(f"cuda available: {ok}")
    if not ok:
        print("\nRESULT: FAIL - PyTorch cannot see a GPU.")
        print("Did you run this with srun/sbatch on a GPU node (not on master1)?")
        sys.exit(1)
    p = torch.cuda.get_device_properties(0)
    print(f"device count  : {torch.cuda.device_count()}")
    print(f"device name   : {p.name}")
    print(f"compute cap.  : {p.major}.{p.minor}")
    print(f"memory        : {p.total_memory / 1024**3:.1f} GB")
    print(f"multiprocessors: {p.multi_processor_count}")
    print(f"bf16 supported: {torch.cuda.is_bf16_supported()}")

    line("Conv train-step test (64x64 sprites)")
    shape, loss = conv_train_step_test()
    print(f"output shape  : {shape}   loss: {loss:.4f}   -> OK")

    line("Speed (matrix multiply)")
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu32 = bench_matmul("cuda", torch.float32)
    gpu16 = bench_matmul("cuda", torch.bfloat16)
    cpu32 = bench_matmul("cpu", torch.float32, n=1024, reps=3)
    print(f"GPU float32   : {gpu32:8.1f} TFLOPS")
    print(f"GPU bfloat16  : {gpu16:8.1f} TFLOPS")
    print(f"CPU float32   : {cpu32:8.3f} TFLOPS")
    print(f"GPU is ~{gpu32 / max(cpu32, 1e-9):.0f}x faster than CPU (float32)")
    print(f"(your laptop GTX 1660 Ti is about 5 TFLOPS float32, for comparison)")

    line("Result")
    print("RESULT: PASS - GPU works with PyTorch.")


if __name__ == "__main__":
    main()
