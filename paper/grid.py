"""Expand a config into generator runs, pools and segmentation jobs.

Config sections used here (see configs/paper/full.yaml for the documented version):
  splits.replicates, splits.n_levels
  seg.models, seg.seeds, seg.epochs, seg.samples_per_epoch, seg.syn_ratio
  pools.n, pools.raw_n, pools.defs.<name>   pool definitions
  phases.<phase>.arms                       list of arm dicts
Arm keys: arm (name), pool (pool def or null), strong, encoder, syn_ratio, epochs,
          n_levels, seeds, models, val, save_ckpt_seeds
"""
from __future__ import annotations

from pathlib import Path

from .common import work_dir

ARM_DEFAULTS = dict(pool=None, strong=True, encoder="imagenet", val="val", save_ckpt_seeds=[])


def n_levels(cfg):
    return [int(n) for n in cfg["splits"]["n_levels"]]


def reps(cfg):
    return list(range(int(cfg["splits"]["replicates"])))


def phase_arms(cfg, phase: str) -> list[dict]:
    seg = cfg["seg"]
    out = []
    for a in cfg["phases"][str(phase)]["arms"]:
        arm = dict(ARM_DEFAULTS)
        arm.update(dict(epochs=int(seg["epochs"]), syn_ratio=float(seg.get("syn_ratio", 0.5)),
                        n_levels=n_levels(cfg), seeds=list(seg["seeds"]), models=list(seg["models"]),
                        samples_per_epoch=int(seg.get("samples_per_epoch", 200))))
        arm.update(a)
        # Symbolic values keep the arm lists identical across profiles (full / smoke):
        #   n_levels: all | primary | low   seeds: all | sweep   epochs: <k>x (multiple of seg.epochs)
        sym_n = {"all": n_levels(cfg), "primary": [int(cfg["splits"]["primary_n"])],
                 "low": [n for n in n_levels(cfg) if n <= int(cfg["splits"]["primary_n"])]}
        if isinstance(arm["n_levels"], str):
            arm["n_levels"] = sym_n[arm["n_levels"]]
        arm["n_levels"] = [int(n) for n in arm["n_levels"]]
        if isinstance(arm["seeds"], str):
            arm["seeds"] = {"all": list(seg["seeds"]), "sweep": list(seg.get("sweep_seeds", seg["seeds"]))}[arm["seeds"]]
        if isinstance(arm["epochs"], str) and arm["epochs"].endswith("x"):
            arm["epochs"] = int(round(float(arm["epochs"][:-1]) * int(seg["epochs"])))
        out.append(arm)
    names = [a["arm"] for a in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate arm names in phase {phase}: {names}")
    return out


def pool_spec_path(cfg, pool: str, rep: int, n: int) -> Path:
    return work_dir(cfg) / "pools" / "specs" / pool / f"rep{rep}_N{n}.pool.json"


def jobs_for(cfg, arms: list[dict]) -> list[dict]:
    jobs = []
    for a in arms:
        for r in reps(cfg):
            for n in a["n_levels"]:
                for model in a["models"]:
                    for s in a["seeds"]:
                        jobs.append(dict(
                            name=f"{a['arm']}__rep{r}__N{n}__{model}__s{s}", arm=a["arm"], rep=r, n=n,
                            model=model, seed=int(s), epochs=int(a["epochs"]),
                            samples_per_epoch=int(a["samples_per_epoch"]),
                            syn_ratio=float(a["syn_ratio"]) if a["pool"] else 0.0, strong=bool(a["strong"]),
                            pool=str(pool_spec_path(cfg, a["pool"], r, n)) if a["pool"] else None,
                            pool_def=a["pool"], encoder=a["encoder"], val=a["val"],
                            save_ckpt=int(s) in [int(x) for x in a["save_ckpt_seeds"]]))
    return jobs


def pool_def(cfg, name: str) -> dict:
    d = dict(cfg["pools"]["defs"][name])
    d.setdefault("n", int(cfg["pools"]["n"]))
    d.setdefault("raw_n", int(cfg["pools"].get("raw_n", d["n"])))
    d.setdefault("select", "first")
    d.setdefault("label", "mask")
    if "bg_ccic_frac" not in d and cfg["pools"].get("bg_ccic_frac") is not None:
        d["bg_ccic_frac"] = float(cfg["pools"]["bg_ccic_frac"])
    return d


def pools_needed(cfg, arms: list[dict]) -> list[tuple[str, int, int]]:
    need = set()
    for a in arms:
        if a["pool"]:
            for r in reps(cfg):
                for n in a["n_levels"]:
                    need.add((a["pool"], r, n))
    return sorted(need)


def generators_needed(cfg, pools: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    need = set()
    for name, r, n in pools:
        d = pool_def(cfg, name)
        if d["source"] in ("student", "control", "sd", "iad"):
            need.add((d.get("gen", "ours"), r, n))  # controls reuse the run's background pool
    return sorted(need)
