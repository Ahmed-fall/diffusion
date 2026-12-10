#!/usr/bin/env python3
"""Export EXP-015 student, TAESD decoder, and EXP-014 teacher to TensorRT 8.2.1-compatible ONNX (opset 13, IR v7)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "exports" / "onnx_trt82"
CKPT_TEACHER = ROOT / "experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt"
CKPT_STUDENT = ROOT / "experiments/EXP_015_student_direct_x0/ckpt_student_direct_x0.pt"
DEFAULT_BASE_CKPT = ROOT / "experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt"
EXPECTED_TEACHER_COND = "clean_bg_hardlatent_geomaug_local_v1"
STUDENT_T = 999
ONNX_OPSET = 13
ONNX_MAX_IR = 7
PARITY_TOL = 1e-4
OUTPUT_FILES = ("exp015_student.onnx", "taesd_decoder.onnx", "exp014_teacher.onnx")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_student(m11, ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ck.get("kind") != "direct_x0_student":
        raise RuntimeError(f"{ckpt_path} is not a direct_x0_student checkpoint (kind={ck.get('kind')!r})")
    for key in ("ema_state", "student_state"):
        if isinstance(ck.get(key), dict) and ck[key]:
            state_key, state = key, ck[key]
            break
    else:
        raise KeyError(f"{ckpt_path} has neither ema_state nor student_state")
    student = m11.TinyUNet(w=(32, 64, 96), tem=128)
    student.load_state_dict(state, strict=True)
    student.eval()
    return student, state_key


def load_teacher(m11, ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ck.get("cond") != EXPECTED_TEACHER_COND:
        raise RuntimeError(f"expected cond {EXPECTED_TEACHER_COND!r}, got {ck.get('cond')!r}")
    args = ck.get("args", {})
    base_ckpt = Path(args.get("teacher_ckpt", str(DEFAULT_BASE_CKPT)))
    if not base_ckpt.is_absolute():
        base_ckpt = ROOT / base_ckpt
    if not base_ckpt.exists():
        base_ckpt = DEFAULT_BASE_CKPT
    unet, _, vae, _, _ = m11._HELP["04b"].build_latent_stack(str(base_ckpt), "cpu")
    unet, _ = m11.add_lora(unet, r=16, alpha=32.0,
                           conv_targets=tuple(args.get("lora_conv_targets", ("conv_shortcut",))))
    unet = m11.extend_conv_in(unet)
    teacher = m11.TeacherAdapter(unet).eval()
    teacher.load_state_dict(ck["unet_state"], strict=True)
    teacher.x0_clip = ck.get("x0_clip")

    from diffusers.models.attention_processor import Attention, AttnProcessor
    for module in teacher.unet.modules():
        if isinstance(module, Attention):
            module.set_processor(AttnProcessor())
    return teacher, vae, ck


def _fuse_one(m11, lora: nn.Module):
    with torch.no_grad():
        if isinstance(lora, m11.LoRALinear):
            lora.base.weight.add_(lora.scale * (lora.lB @ lora.lA))
            return
        if isinstance(lora, m11.LoRAConv2d):
            w_a = lora.lA.weight[:, :, 0, 0]
            w_b = lora.lB.weight[:, :, 0, 0]
            if lora.base.groups != 1 or lora.base.stride != (1, 1) or lora.base.dilation != (1, 1):
                raise RuntimeError("unsupported LoRA conv merge geometry")
            kh, kw = lora.base.kernel_size
            lora.base.weight[:, :, (kh - 1) // 2, (kw - 1) // 2].add_(lora.scale * (w_b @ w_a))
            if lora.base.bias is not None:
                bias = w_b @ lora.lA.bias + lora.lB.bias
                lora.base.bias.add_(lora.scale * bias)
            return
        raise TypeError(f"unexpected LoRA module {type(lora)}")


def fuse_lora(m11, module: nn.Module) -> int:
    merged = 0
    for name, child in list(module.named_children()):
        if isinstance(child, (m11.LoRALinear, m11.LoRAConv2d)):
            _fuse_one(m11, child)
            setattr(module, name, child.base)
            merged += 1
        else:
            merged += fuse_lora(m11, child)
    return merged


class FixedTimestepStudent(nn.Module):
    def __init__(self, student: nn.Module, t: int = STUDENT_T):
        super().__init__()
        self.student = student
        self.register_buffer("t", torch.tensor([t], dtype=torch.long))

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        return self.student(cond, self.t)


class TAESDDecoderWrapper(nn.Module):
    def __init__(self, taesd: nn.Module):
        super().__init__()
        self.taesd = taesd

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.taesd.decode(latent, return_dict=False)[0]


def check_and_save_onnx(proto: onnx.ModelProto, out_path: Path):
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in proto.graph.initializer):
        raise RuntimeError(f"{out_path.name}: refusing to keep external initializers")
    proto.ir_version = min(proto.ir_version, ONNX_MAX_IR)
    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(out_path), save_as_external_data=False)
    sidecar = Path(str(out_path) + ".data")
    if sidecar.exists():
        raise RuntimeError(f"{out_path.name}: external data sidecar was written")

    m = onnx.load(str(out_path))
    onnx.checker.check_model(str(out_path))
    if m.ir_version > ONNX_MAX_IR:
        raise RuntimeError(f"{out_path.name}: ir_version={m.ir_version} > {ONNX_MAX_IR}")
    opsets = {(o.domain or "ai.onnx"): o.version for o in m.opset_import}
    if opsets != {"ai.onnx": ONNX_OPSET}:
        raise RuntimeError(f"{out_path.name}: expected opset {ONNX_OPSET}, got {opsets}")
    bad_domains = sorted({n.domain for n in m.graph.node if n.domain not in ("", "ai.onnx")})
    if bad_domains:
        raise RuntimeError(f"{out_path.name}: non-standard op domains {bad_domains}")
    sdpa = sorted({n.op_type for n in m.graph.node if n.op_type in ("Attention", "ScaledDotProductAttention")})
    if sdpa:
        raise RuntimeError(f"{out_path.name}: exported attention-SDPA ops {sdpa}")
    for value in list(m.graph.input) + list(m.graph.output):
        dims = [d.dim_value for d in value.type.tensor_type.shape.dim]
        if any(d <= 0 for d in dims):
            raise RuntimeError(f"{out_path.name}: non-static tensor {value.name} dims={dims}")
    return m


def export_trt82_onnx(model: nn.Module, dummy_inputs: tuple, input_names, output_names, out_path: Path):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        pt_out = model(*dummy_inputs)
    if isinstance(pt_out, (tuple, list)):
        refs = tuple(pt_out)
    else:
        refs = (pt_out,)

    torch.onnx.export(
        model,
        dummy_inputs,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=ONNX_OPSET,
        dynamo=False,
        do_constant_folding=True,
        export_params=True,
        dynamic_axes=None,
    )

    m = check_and_save_onnx(onnx.load(str(out_path)), out_path)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feed = {name: t.detach().cpu().numpy() for name, t in zip(input_names, dummy_inputs)}
    outs = sess.run(None, feed)
    if len(outs) != len(refs):
        raise RuntimeError(f"{out_path.name}: {len(outs)} ORT outputs vs {len(refs)} torch outputs")
    diffs = [float(np.max(np.abs(o.astype(np.float64) - r.detach().cpu().numpy().astype(np.float64))))
             for o, r in zip(outs, refs)]
    max_diff = max(diffs)
    if not max_diff < PARITY_TOL:
        raise RuntimeError(f"{out_path.name}: ORT parity {max_diff:.3e} >= {PARITY_TOL}")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[OK] {out_path.name}: {size_mb:.2f} MB, opset={ONNX_OPSET}, ir_version={m.ir_version}, "
          f"nodes={len(m.graph.node)}, ORT parity={max_diff:.2e}")
    return max_diff


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_FILES:
        for stale in (OUT_DIR / name, OUT_DIR / (name + ".data")):
            if stale.exists():
                stale.unlink()

    m11 = load_module(ROOT / "scripts/11_train_inpaint_and_distill.py", "m11_inpaint")

    print("\n=== [1/3] Exporting EXP-015 1-Step Direct-x0 Student ===")
    student, state_key = load_student(m11, CKPT_STUDENT)
    print(f"     loaded strict EMA/raw state: {state_key}")
    export_trt82_onnx(
        FixedTimestepStudent(student),
        (torch.randn(1, 9, 32, 32),),
        ["cond"],
        ["z0_hat"],
        OUT_DIR / "exp015_student.onnx",
    )

    teacher, taesd, teacher_ck = load_teacher(m11, CKPT_TEACHER)

    print("\n=== [2/3] Exporting TAESD Decoder ===")
    export_trt82_onnx(
        TAESDDecoderWrapper(taesd),
        (torch.randn(1, 4, 32, 32),),
        ["latent"],
        ["image"],
        OUT_DIR / "taesd_decoder.onnx",
    )

    print("\n=== [3/3] Exporting EXP-014 Teacher (LoRA-merged) ===")
    cond = torch.randn(1, 9, 32, 32)
    timestep = torch.tensor([500], dtype=torch.long)
    with torch.no_grad():
        pre_fuse = teacher(cond, timestep).clone()
    n_merged = fuse_lora(m11, teacher.unet)
    with torch.no_grad():
        post_fuse = teacher(cond, timestep)
    fuse_diff = float((pre_fuse - post_fuse).abs().max())
    if not fuse_diff < PARITY_TOL:
        raise RuntimeError(f"LoRA merge changed outputs by {fuse_diff:.3e}")
    if any(isinstance(mod, (m11.LoRALinear, m11.LoRAConv2d)) for mod in teacher.unet.modules()):
        raise RuntimeError("unfused LoRA layers remain after merge")
    print(f"     merged {n_merged} LoRA layers into base Linear/Conv2d weights "
          f"(pre/post max_abs_diff={fuse_diff:.2e}, cond={teacher_ck.get('cond')})")
    export_trt82_onnx(
        teacher,
        (cond, timestep),
        ["cond", "timestep"],
        ["eps_pred"],
        OUT_DIR / "exp014_teacher.onnx",
    )

    leftovers = sorted(p.name for p in OUT_DIR.glob("*.data"))
    if leftovers:
        raise RuntimeError(f"external data sidecars present: {leftovers}")
    print("\n[24] all exports written to", OUT_DIR)


if __name__ == "__main__":
    main()
