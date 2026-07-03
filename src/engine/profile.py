"""Resource profiling: params, FLOPs/MAdds, and train/inference throughput (Tables 11-12).

The paper compares parameter count, memory, MAdds, FLOPs, and images/sec on GPU and CPU.
FLOP counting uses fvcore if available and degrades to a clear note otherwise.
"""
from __future__ import annotations

import time

import torch

from ..models.registry import build_model


def count_params(model) -> float:
    """Total parameters in millions (matches Table 11 'Params (M)')."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def count_flops(model, size: int = 224) -> dict:
    """FLOPs / MAdds for a single 224x224x3 forward pass, via fvcore if present.

    fvcore reports MAdds (multiply-accumulate). FLOPs ~= 2 x MAdds. Returns millions.
    """
    model.eval()
    dummy = torch.randn(1, 3, size, size)
    try:
        from fvcore.nn import FlopCountAnalysis

        madds = FlopCountAnalysis(model, dummy).total()  # fvcore counts MACs
        return {"MAdds_M": madds / 1e6, "MFLOPs": 2 * madds / 1e6, "backend": "fvcore"}
    except Exception as e:  # noqa: BLE001 — optional dependency / unsupported op
        return {"MAdds_M": None, "MFLOPs": None, "backend": f"unavailable ({e})"}


@torch.no_grad()
def measure_throughput(model, device, batch_size=128, size=224, n_batches=50, mode="inference"):
    """Images/sec for inference (or a fwd+bwd 'training' step) at a given batch size."""
    model.to(device)
    x = torch.randn(batch_size, 3, size, size, device=device)
    is_train = mode == "training"
    model.train(is_train)
    crit = torch.nn.CrossEntropyLoss()
    y = torch.randint(0, 9, (batch_size,), device=device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4) if is_train else None

    def step():
        if is_train:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        else:
            model(x)

    for _ in range(3):  # warmup
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_batches):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return batch_size * n_batches / dt


def profile_model(name, cfg, device, num_classes=9) -> dict:
    """One row of the resource/throughput tables for a given architecture."""
    size = cfg["render"]["size"]
    model = build_model(name, num_classes, pretrained=False)
    row = {"model": name, "params_M": count_params(model)}
    row.update(count_flops(model, size))

    nb = cfg["profile"]["throughput_batches"]
    bs = cfg["train"]["batch_size"]
    row["train_imgs_per_s_gpu"] = measure_throughput(model, device, bs, size, nb, "training")
    row["infer_imgs_per_s_gpu"] = measure_throughput(model, device, bs, size, nb, "inference")
    if cfg["profile"]["measure_cpu"]:
        cpu = torch.device("cpu")
        row["infer_imgs_per_s_cpu"] = measure_throughput(model, cpu, bs, size, max(10, nb // 5), "inference")
    return row
