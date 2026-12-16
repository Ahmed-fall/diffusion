"""Sealed held-out target datasets for the final confirmatory run (Zou et al., IEEE TIP 2019).

CRKWH100 (line-scan, visible light), CrackLS315 (line-scan, laser light) and Stone331
(stone surfaces, with surface ROI masks). Licence: annotations are for non-commercial
research and education only. They are never redistributed by this repo.

Stages (all safe to re-run; nothing here trains or scores a model):
    python -m paper.heldout download --config configs/paper/iad.yaml
    python -m paper.heldout build    --config configs/paper/iad.yaml
    python -m paper.heldout audit    --config configs/paper/iad.yaml

SEAL: `load_sealed()` refuses to return data until records/freeze.json exists (the freeze
commit of the method and analysis plan). Until then only counts and leakage checks are allowed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .common import CRACK500, PAVEMENT_ZIPS, ROOT, load_config, log, md5_file, read_rgb_256, save_npz_atomic, \
    work_dir, write_json
from .evalsets import ARCHIVES, IMG_EXT, safe_extract

RAW = ROOT / "data" / "raw" / "heldout_sealed"
FREEZE = ROOT / "records" / "freeze.json"
NAMES = ["crkwh100", "crackls315", "stone331"]

# Public OneDrive shares listed in github.com/qinnzou/DeepCrack (README).
SHARES = {
    "images": "https://1drv.ms/f/s!AittnGm6vRKLtylBkxVXw5arGn6R",       # CrackLS315/, CRKWH100/, Stone331/, Stone331_mask/
    "crkwh100_gt": "https://1drv.ms/f/s!AittnGm6vRKLglyfiCw_C6BDeFsP",
    "crackls315_gt": "https://1drv.ms/u/s!AittnGm6vRKLg0HrFfJNhP2Ne1L5?e=WYbPvF",
    "stone331_gt": "https://1drv.ms/f/s!AittnGm6vRKLwiL55f7f0xdpuD9_",
}
_API = "https://my.microsoftpersonalcontent.com/_api/v2.0"
_APP = "5cbed6ac-a083-4e14-b191-b4ba07653de2"  # anonymous viewer app id used by the OneDrive web UI


# ------------------------------------------------------------------ download
def _token() -> str:
    req = urllib.request.Request("https://api-badgerp.svc.ms/v1.0/token", data=json.dumps({"appId": _APP}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))["token"]


def _get(url: str, tok: str, raw: bool = False):
    req = urllib.request.Request(url, headers={"Authorization": "Badger " + tok, "Prefer": "autoredeem"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read() if raw else json.load(r)


def _share_id(link: str) -> str:
    return "u!" + base64.urlsafe_b64encode(link.encode()).decode().rstrip("=")


def _walk(item_url: str, tok: str, rel: Path, out: list):
    d = _get(item_url + "?$expand=children", tok)
    if "folder" not in d:
        out.append((rel / d["name"], d))
        return
    kids = list(d.get("children", []))
    nxt = d.get("children@odata.nextLink")
    while nxt:  # folders above 200 items are paged
        page = _get(nxt, tok)
        kids += page.get("value", [])
        nxt = page.get("@odata.nextLink")
    for c in kids:
        if "folder" in c:
            _walk(f"{_API}/drives/{c['parentReference']['driveId']}/items/{c['id']}", tok, rel / d["name"], out)
        else:
            out.append((rel / d["name"] / c["name"], c))


def _sha1(fp: Path) -> str:
    h = hashlib.sha1()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _fetch(rel: Path, it: dict, tok: str) -> dict:
    fp = RAW / "download" / rel
    size = int(it.get("size", -1))
    sha = (it.get("file", {}).get("hashes", {}) or {}).get("sha1Hash")
    if not (fp.exists() and fp.stat().st_size == size):
        fp.parent.mkdir(parents=True, exist_ok=True)
        url = it.get("@content.downloadUrl")
        for k in range(5):
            try:
                data = urllib.request.urlopen(url, timeout=300).read() if url else _get(
                    f"{_API}/drives/{it['parentReference']['driveId']}/items/{it['id']}/content", tok, raw=True)
                break
            except Exception as e:  # transient network errors
                if k == 4:
                    raise
                log(f"[heldout] retry {rel} ({type(e).__name__})")
                time.sleep(3 * (k + 1))
        tmp = fp.with_suffix(fp.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(fp)
    if fp.stat().st_size != size:
        raise RuntimeError(f"size mismatch for {rel}: {fp.stat().st_size} != {size}")
    if sha and _sha1(fp) != sha.upper():
        raise RuntimeError(f"sha1 mismatch for {rel}")
    return dict(path=str(rel), size=size, sha1=sha)


def download(cfg: dict):
    tok = _token()
    manifest = []
    for key, link in SHARES.items():
        files = []
        _walk(f"{_API}/shares/{_share_id(link)}/driveitem", tok, Path(key), files)
        log(f"[heldout] {key}: {len(files)} files")
        with ThreadPoolExecutor(max_workers=8) as ex:
            manifest += list(ex.map(lambda ri: _fetch(ri[0], ri[1], tok), files))
    for z in (RAW / "download").rglob("*.zip"):
        dest = z.parent / z.stem
        if not dest.exists():
            safe_extract(z, dest)
    write_json(RAW / "download_manifest.json", dict(files=manifest, n=len(manifest), when=time.ctime()))
    log(f"[heldout] downloaded/verified {len(manifest)} files -> {RAW / 'download'}")


# --------------------------------------------------------------------- build
def _images(root: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXT}


def _find_dir(base: Path, name: str) -> Path:
    hits = [p for p in base.rglob("*") if p.is_dir() and p.name.lower() == name.lower()]
    if not hits:
        raise FileNotFoundError(f"{name} not found under {base}")
    return hits[0]


def _bin(p: Path, size=None) -> np.ndarray:
    a = Image.open(p).convert("L")
    if size:
        a = a.resize(size, Image.NEAREST)
    a = np.asarray(a)
    m = a > (127 if a.max() > 1 else 0)
    return ~m if m.mean() > 0.5 else m


def _layout(cfg: dict) -> dict[str, dict]:
    dl = RAW / "download"
    imgs = dl / "images"
    return {
        "crkwh100": dict(img=_find_dir(imgs, "CRKWH100"), gt=dl / "crkwh100_gt"),
        "crackls315": dict(img=_find_dir(imgs, "CrackLS315"), gt=dl / "crackls315_gt"),
        "stone331": dict(img=_find_dir(imgs, "Stone331"), gt=dl / "stone331_gt",
                         roi=_find_dir(imgs, "Stone331_mask")),
    }


def build(cfg: dict) -> dict:
    """Pair images with GT (and Stone331 ROI) and write sealed 256x256 caches + full-res manifests."""
    out = work_dir(cfg) / "cache" / "heldout_sealed"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, lay in _layout(cfg).items():
        im, gt = _images(lay["img"]), _images(lay["gt"])
        roi = _images(lay["roi"]) if "roi" in lay else {}
        keys = sorted(set(im) & set(gt) & (set(roi) if roi else set(im)))
        if not keys:
            raise RuntimeError(f"{name}: no image/GT pairs (img {len(im)}, gt {len(gt)})")
        xs = np.stack([read_rgb_256(im[k]) for k in keys])
        ys = np.stack([_bin(gt[k], (256, 256)).astype(np.uint8) for k in keys])
        rs = np.stack([(np.asarray(Image.open(roi[k]).convert("L").resize((256, 256), Image.NEAREST)) > 127)
                       .astype(np.uint8) for k in keys]) if roi else np.ones_like(ys)
        # thin 1-px GT: also keep an "any crack pixel in the block" version (choose one at the freeze)
        ys_any = np.stack([(np.asarray(Image.fromarray(_bin(gt[k]).astype(np.uint8) * 255)
                                       .resize((256, 256), Image.BOX)) > 0).astype(np.uint8) for k in keys])
        save_npz_atomic(out / f"{name}.npz", imgs=xs, masks=ys, masks_any=ys_any, roi=rs, names=np.array(keys))
        # CrackLS315 names are <scene>-<view> (121 scenes, 1-4 views): splits must keep a scene together
        rows = [dict(key=k, group=k.split("-")[0], img=str(im[k]), gt=str(gt[k]), roi=str(roi[k]) if roi else "")
                for k in keys]
        write_json(out / f"{name}_pairs.json", rows)
        summary[name] = dict(n_pairs=len(keys), unpaired_img=len(set(im) - set(keys)),
                             unpaired_gt=len(set(gt) - set(keys)),
                             img_size=list(Image.open(im[keys[0]]).size),
                             crack_px_pct=round(float(ys.mean() * 100), 3),
                             crack_px_pct_any=round(float(ys_any.mean() * 100), 3),
                             roi_px_pct=round(float(rs.mean() * 100), 2),
                             n_groups=len({r["group"] for r in rows}))
        log(f"[heldout] {name}: {summary[name]}")
    write_json(out / "build_summary.json", summary)
    return summary


# --------------------------------------------------------------------- audit
def _dhash(img: Image.Image) -> int:
    a = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), np.int16)
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def _hash_file_bytes(b: bytes) -> tuple[str, int]:
    return hashlib.md5(b).hexdigest(), _dhash(Image.open(io.BytesIO(b)))


def _deepcrack_zip(cfg: dict | None = None) -> Path | None:
    cand = [ROOT / "data" / "raw" / "DeepCrack.zip"]
    if cfg is not None:
        cand.append(work_dir(cfg) / "cache" / "raw_ext" / "DeepCrack.zip")
    cand.append(ROOT / "experiments" / "paper" / "cache" / "raw_ext" / "DeepCrack.zip")
    for p in cand:
        if p.exists():
            return p
    return None


def _reference_hashes(cfg: dict | None = None) -> dict[str, list[tuple[str, str, int]]]:
    """(id, md5, dhash) for every image the method has seen or been evaluated on."""
    refs: dict[str, list] = {}
    refs["crack500"] = [(str(p), md5_file(p), _dhash(Image.open(p))) for p in sorted(CRACK500.rglob("*"))
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and "mask" not in str(p).lower()]
    ccic = ROOT / "data" / "raw" / "ccic"
    refs["ccic"] = [(str(p), md5_file(p), _dhash(Image.open(p))) for p in sorted(ccic.rglob("*"))
                    if p.suffix.lower() in IMG_EXT]
    for name, (img_zip, _) in ARCHIVES.items():
        rows = []
        with zipfile.ZipFile(PAVEMENT_ZIPS / img_zip) as z:
            for n in z.namelist():
                if Path(n).suffix.lower() in IMG_EXT:
                    md5, dh = _hash_file_bytes(z.read(n))
                    rows.append((n, md5, dh))
        refs[name] = rows
    dc = _deepcrack_zip(cfg)
    if dc is not None:
        with zipfile.ZipFile(dc) as z:
            refs["deepcrack"] = [(n, *_hash_file_bytes(z.read(n))) for n in z.namelist()
                                 if Path(n).suffix.lower() in IMG_EXT and "_img" in n]
    return refs


def _ref_image(src: str, ident: str, cfg: dict | None = None) -> Image.Image:
    if src in ARCHIVES:
        with zipfile.ZipFile(PAVEMENT_ZIPS / ARCHIVES[src][0]) as z:
            return Image.open(io.BytesIO(z.read(ident)))
    if src == "deepcrack":
        dc = _deepcrack_zip(cfg)
        if dc is None:
            raise FileNotFoundError("DeepCrack.zip not found")
        with zipfile.ZipFile(dc) as z:
            return Image.open(io.BytesIO(z.read(ident)))
    return Image.open(ident)


def _ncc(a: Image.Image, b: Image.Image, s: int = 64) -> float:
    def g(im):
        x = np.asarray(im.convert("L").resize((s, s), Image.BILINEAR), np.float32)
        x -= x.mean()
        return x / (np.linalg.norm(x) + 1e-6)
    return float((g(a) * g(b)).sum())


def audit(cfg: dict, max_hamming: int = 6, dup_ncc: float = 0.97) -> dict:
    """Exact (MD5) overlap, then near-duplicate candidates (64-bit dHash, Hamming <= max_hamming)
    verified by 64x64 grey normalised cross-correlation (duplicate if NCC >= dup_ncc).

    dHash alone over-flags flat line-scan pavement: unrelated frames share the illumination
    gradient (manual check 2026-12-14: top candidates NCC ~0.93 were different cracks)."""
    out = work_dir(cfg) / "cache" / "heldout_sealed"
    refs = _reference_hashes(cfg)
    ref_all = [(src, i, m, h) for src, rows in refs.items() for (i, m, h) in rows]
    ref_md5 = {m: (src, i) for src, i, m, _ in ref_all}
    ref_h = np.array([h for *_, h in ref_all], dtype=np.uint64)
    res = dict(reference_counts={k: len(v) for k, v in refs.items()}, max_hamming=max_hamming,
               dup_ncc=dup_ncc, datasets={})
    held_hashes = {}
    for name in NAMES:
        rows = json.load(open(out / f"{name}_pairs.json"))
        exact, near = [], []
        hs = []
        for r in rows:
            p = Path(r["img"])
            m, h = md5_file(p), _dhash(Image.open(p))
            hs.append(h)
            if m in ref_md5:
                exact.append(dict(key=r["key"], match=ref_md5[m]))
            x = np.bitwise_xor(ref_h, np.uint64(h))
            ham = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
            cand = np.where(ham <= max_hamming)[0]
            if len(cand):
                im = Image.open(p)
                scored = sorted(((_ncc(im, _ref_image(*ref_all[c][:2], cfg=cfg)), c) for c in cand[:50]), reverse=True)
                best, c = scored[0]
                near.append(dict(key=r["key"], match=ref_all[c][:2], hamming=int(ham[c]), ncc=round(best, 4),
                                 duplicate=bool(best >= dup_ncc)))
        held_hashes[name] = hs
        dups = [x for x in near if x["duplicate"]]
        res["datasets"][name] = dict(n=len(rows), exact_dup=len(exact), dhash_candidates=len(near),
                                     near_dup=len(dups), max_ncc=max([x["ncc"] for x in near], default=None),
                                     exact=exact[:20], near_dup_list=dups, top_candidates=sorted(
                                         near, key=lambda x: -x["ncc"])[:10])
        log(f"[heldout-audit] {name}: n={len(rows)} exact={len(exact)} dhash_candidates={len(near)} "
            f"verified_near_dup(NCC>={dup_ncc})={len(dups)} max_ncc={res['datasets'][name]['max_ncc']}")
    cross = 0
    for a in NAMES:
        for b in NAMES:
            if a < b:
                cross += sum(1 for h in held_hashes[a] if h in set(held_hashes[b]))
    res["cross_heldout_identical_dhash"] = cross
    res["passed"] = all(d["exact_dup"] == 0 and d["near_dup"] == 0 for d in res["datasets"].values())
    write_json(out / "audit_heldout.json", res)
    log(f"[heldout-audit] {'PASS' if res['passed'] else 'REVIEW NEEDED'} -> {out / 'audit_heldout.json'}")
    return res


# ---------------------------------------------------------------------- seal
def load_sealed(cfg: dict, name: str, mask_key: str | None = None):
    """Only for the single confirmatory run after the freeze commit."""
    if not FREEZE.exists():
        raise PermissionError("held-out sets are sealed: create records/freeze.json (freeze commit) first")
    freeze = json.load(open(FREEZE))
    mk = mask_key or freeze.get("mask_key") or freeze.get("data", {}).get("mask_key") or "masks"
    z = np.load(work_dir(cfg) / "cache" / "heldout_sealed" / f"{name}.npz")
    if mk not in z.files:
        raise KeyError(f"{name}.npz has no mask key '{mk}' (keys {z.files})")
    log(f"[heldout] UNSEALED {name} (mask_key={mk}) under freeze {freeze.get('commit')}")
    return z["imgs"], z[mk], z["roi"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["download", "build", "audit", "all"])
    ap.add_argument("--config", default="configs/paper/iad.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.stage in ("download", "all"):
        download(cfg)
    if a.stage in ("build", "all"):
        build(cfg)
    if a.stage in ("audit", "all"):
        audit(cfg)


if __name__ == "__main__":
    main()
