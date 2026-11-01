"""Phase 1A environment smoke test.

Verifies the edge_diff environment can:
  * see the CUDA device and its compute capability (must include sm_120 for RTX 50xx)
  * run bf16 autocast matmul
  * build the compact class-conditioned UNet2DModel and do one fwd/bwd step
  * instantiate DDPMScheduler / DDIMScheduler / AutoencoderTiny and EMAModel
  * round-trip a checkpoint deterministically
Exits non-zero on any failure.
"""
import inspect
import json
import sys

import torch
import torch.nn.functional as F


def main() -> int:
    import diffusers
    import torchvision
    import transformers

    report = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "torchvision": torchvision.__version__,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "arch_list": torch.cuda.get_arch_list(),
    }
    if torch.cuda.is_available():
        report["gpu_name"] = torch.cuda.get_device_name(0)
        report["compute_capability"] = torch.cuda.get_device_capability(0)
        report["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        report["vram_total_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2
        )
    print(json.dumps(report, indent=2))

    assert torch.cuda.is_available(), "CUDA not available"
    assert "sm_120" in report["arch_list"], "torch build lacks sm_120 kernels for RTX 50xx"
    device = "cuda"

    # bf16 matmul
    a = torch.randn(512, 512, device=device, dtype=torch.bfloat16)
    b = torch.randn(512, 512, device=device, dtype=torch.bfloat16)
    _ = a @ b
    torch.cuda.synchronize()
    print("bf16 matmul OK")

    # scheduler + EMA API checks
    from diffusers import (
        AutoencoderTiny,
        DDIMScheduler,
        DDPMScheduler,
        UNet2DModel,
    )
    from diffusers.optimization import get_cosine_schedule_with_warmup
    from diffusers.training_utils import EMAModel

    print("EMAModel signature:", inspect.signature(EMAModel.__init__))
    try:
        ema = EMAModel(
            torch.nn.Linear(2, 2).parameters(),
            decay=0.9995,
            use_ema_warmup=True,
            inv_gamma=1.0,
            power=0.75,
        )
        report["ema_warmup_kwarg"] = True
    except TypeError as exc:
        print("EMAModel does not accept use_ema_warmup:", exc)
        ema = EMAModel(torch.nn.Linear(2, 2).parameters(), decay=0.9995)
        report["ema_warmup_kwarg"] = False
    del ema

    unet = UNet2DModel(
        sample_size=128,
        in_channels=3,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=(64, 128, 256, 256),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
        num_class_embeds=2,
    ).to(device)
    total_params = sum(p.numel() for p in unet.parameters())
    report["unet_params"] = total_params
    print(f"UNet2DModel params: {total_params:,}")

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="epsilon",
    )
    Optim = torch.optim.AdamW(unet.parameters(), lr=1e-4, weight_decay=1e-4)
    lr_sched = get_cosine_schedule_with_warmup(Optim, num_warmup_steps=500, num_training_steps=15000)

    x = torch.randn(4, 3, 128, 128, device=device)
    labels = torch.tensor([0, 1, 1, 0], device=device, dtype=torch.long)
    noise = torch.randn_like(x)
    t = torch.randint(0, 1000, (4,), device=device).long()
    xt = noise_scheduler.add_noise(x, noise, t)

    Optim.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        pred = unet(xt, t, class_labels=labels).sample
        loss = F.mse_loss(pred.float(), noise)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
    Optim.step()
    lr_sched.step()
    torch.cuda.synchronize()
    print(f"fwd/bwd bf16 OK | loss={loss.item():.4f} | peak_vram_gb="
          f"{torch.cuda.max_memory_allocated() / 1024 ** 3:.2f}")

    # sample with DDIM
    ddim = DDIMScheduler.from_config(noise_scheduler.config)
    ddim.set_timesteps(20, device=device)
    unet.eval()
    with torch.no_grad():
        ys = torch.randn(2, 3, 128, 128, device=device)
        for ts in ddim.timesteps:
            tb = torch.full((2,), ts, device=device, dtype=torch.long)
            ys = ddim.step(unet(ys, tb, class_labels=torch.tensor([1, 1], device=device)).sample, ts, ys).prev_sample
    print("DDIM 20-step sampling OK", tuple(ys.shape))

    # AutoencoderTiny class importable (weights fetched separately in script 02)
    assert hasattr(AutoencoderTiny, "from_pretrained")
    print("AutoencoderTiny import OK")

    # deterministic checkpoint round-trip
    sd = {k: v.detach().clone() for k, v in unet.state_dict().items()}
    unet2 = UNet2DModel.from_config(unet.config).to(device)
    unet2.load_state_dict(sd)
    unet2.eval()
    unet.eval()
    with torch.no_grad():
        z = torch.randn(1, 3, 128, 128, device=device)
        tt = torch.full((1,), 500, device=device, dtype=torch.long)
        a1 = unet(z, tt, class_labels=torch.tensor([1], device=device)).sample
        a2 = unet2(z, tt, class_labels=torch.tensor([1], device=device)).sample
    diff = (a1 - a2).abs().max().item()
    print(f"checkpoint reload max-abs-diff: {diff:.3e}")
    assert diff == 0.0, "checkpoint reload not bit-exact"

    report["status"] = "OK"
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
