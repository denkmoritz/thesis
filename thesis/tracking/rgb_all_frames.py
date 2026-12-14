"""
Fused and no-zone RGB detections on every video frame (runs on PALMA).

Builds each 3-channel image (zone, motion, grey) in memory as zones/detector_zones.py does
and runs the trained models on it.

Copy into the YOLOv7 root and run there:
  python3 tracking/rgb_all_frames.py --scene 3_m-h-h --pack <dir> --video-dir <dir> --check-dir <png dir> --out <dir> [--seed k]
Output: <out>/<scene>_<fused|nozone>[_s<k>].npz, det (n, 6) = frame, x1, y1, x2, y2, confidence
"""

import argparse
import glob
import json
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np

RGB_W, RGB_H = 1920, 1200
OFFSETS = sorted({-10, -8, -6, -5, -4, -2, -1, 0, 1, 2, 4, 5, 6, 8, 10})  # as motion/motion_maps.py
MEDIAN_OFFSETS = list(range(-10, 11, 2))
MOTION_GAIN = 2.0
KEEP_CONF = 0.01
CHUNK = 48  # frames per worker task
# {suffix} = "" for seed 0 (the original runs), "_s1" / "_s2" for the seed repeats (m3d_seeds / train_fused_no_zone_seeds.slurm)
MODELS = {"fused": "runs/train/m3d_{scene}_A{suffix}/weights/last.pt",
          "nozone": "runs/train/m3_{scene}_nozone{suffix}/weights/last.pt"}
IMG_SIZE, SHAPE, PAD = 1600, (1024, 1632), (16, 12)  # resized 1600 x 1000, padded to 1632 x 1024


# ---------- image building (numpy + cv2 only) ----------

class Pack:
    """Zone parameters and DVS records of one scene, written by tracking/rgb_all_frames_prepare.py."""

    def __init__(self, pack_dir, scene):
        z = np.load(f"{pack_dir}/{scene}_zone.npz")
        g = np.load(f"{pack_dir}/grid.npz")
        self.gx, self.gy = g["gx"], g["gy"]
        self.sigma_rows, self.sigma_vals = z["sigma_rows"], z["sigma_vals"]
        self.coef, self.to_rgb, self.h_scale = z["coef"], float(z["to_rgb"]), float(z["h_scale"])
        self.d_lo, self.d_hi = float(z["d_lo"]), float(z["d_hi"])
        self.recs = {}
        for f, xd, yd, h in zip(z["rec_frame"], z["rec_xd"], z["rec_yd"], z["rec_h"]):
            self.recs.setdefault(int(f), []).append((xd, yd, float(h)))
        self.n_video = int(z["n_video"])
        self.masks = json.loads(str(z["masks"])) if "masks" in z else []
        for m in self.masks:
            m["frames"] = set(m["frames"])

    def zone(self, f, k=-1):
        """Zone weight map of RGB frame f (as Zone.weights over all pixels, max over records at f+k and f)."""
        w = np.zeros((RGB_H, RGB_W))
        a, b, c = self.coef
        x, y = self.gx, self.gy
        sig = np.interp(y, self.sigma_rows, self.sigma_vals)
        for xd, yd, h in self.recs.get(f + k, []) + self.recs.get(f, []):
            across = (y - (yd + a + b * x) / (1 - c)) * self.to_rgb
            half = h * self.h_scale / 2
            excess = np.maximum(np.abs(across) - half, 0)
            wa = np.exp(-excess ** 2 / (2 * sig ** 2))
            d = xd - x
            outside = np.maximum(self.d_lo - d, 0) + np.maximum(d - self.d_hi, 0)
            wa *= np.exp(-(outside * self.to_rgb) ** 2 / (2 * sig ** 2))
            w = np.maximum(w, wa)
        return w


def motion(frames):
    """As motion/motion_maps.py motion_maps(...)['median'], or None if fewer than 5 frames."""
    blur = {k: cv2.GaussianBlur(v, (0, 0), 1.5) for k, v in frames.items()}
    stack = [blur[k] for k in MEDIAN_OFFSETS if k in blur]
    if len(stack) < 5:
        return None
    m = cv2.absdiff(blur[0], np.median(np.stack(stack), axis=0).astype(np.uint8)).max(axis=2)
    return cv2.blur(m, (5, 5))


def build(pack, f, frames, with_zone=True):
    """The 3-channel image of RGB frame f (stored order blue = zone, green = motion, red = grey)."""
    m = motion(frames)
    m = np.zeros((RGB_H, RGB_W), np.uint8) if m is None else m
    for mk in pack.masks:
        if any(q in mk["frames"] for q in range(f - 10, f + 11)):
            m[max(0, mk["top"] - 10):mk["bottom"] + 10, max(0, mk["left"] - 10):mk["right"] + 10] = 0
    zone = np.uint8(np.rint(pack.zone(f) * 255)) if with_zone else np.zeros((RGB_H, RGB_W), np.uint8)
    return np.dstack([zone, np.uint8(np.clip(m.astype(np.float32) * MOTION_GAIN, 0, 255)),
                      cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)])


def frames_around(video, wanted, n_video):
    """Yield (f, {offset: frame}) for the sorted frames in wanted, decoding the video once from the first one."""
    cap = cv2.VideoCapture(video)
    lo, hi = max(0, wanted[0] + OFFSETS[0]), min(n_video - 1, wanted[-1] + OFFSETS[-1])
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    buf = {}
    todo = list(wanted)
    for i in range(lo, hi + 1):
        ok, img = cap.read()
        if not ok:
            break
        buf[i] = img
        while todo and (i >= min(n_video - 1, todo[0] + OFFSETS[-1])):
            f = todo.pop(0)
            yield f, {q - f: buf[q] for q in range(f + OFFSETS[0], f + OFFSETS[-1] + 1) if q in buf and q - f in OFFSETS}
        for q in [q for q in buf if todo and q < todo[0] + OFFSETS[0]]:
            del buf[q]
    cap.release()
    for f in todo:  # the video ended early: use what was read
        if f in buf:
            yield f, {q - f: buf[q] for q in range(f + OFFSETS[0], f + OFFSETS[-1] + 1) if q in buf and q - f in OFFSETS}


def letterbox(img):
    """As test.py: load_image (INTER_AREA to 1600 px) + letterbox to the batch shape (auto=False, scaleup=False)."""
    img = cv2.resize(img, (IMG_SIZE, int(round(RGB_H * IMG_SIZE / RGB_W))), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(img, PAD[1], PAD[1], PAD[0], PAD[0], cv2.BORDER_CONSTANT, value=(114, 114, 114))


_WORKER = {}


def _init(pack_dir, scene, video):
    _WORKER.update(pack=Pack(pack_dir, scene), video=video)


def _chunk(frames):
    pack = _WORKER["pack"]
    out = []
    for f, fr in frames_around(_WORKER["video"], frames, pack.n_video):
        img = build(pack, f, fr)
        out.append((f, letterbox(img)))
    return out


# ---------- PALMA run ----------

def check(pack, video, png_dir, scene):
    pngs = sorted(glob.glob(f"{png_dir}/{scene}_frame_*.png"))
    frames = [int(p[-10:-4]) for p in pngs]
    diff, n = np.zeros(3), 0
    worst = 0
    for (f, fr), p in zip(frames_around(video, frames, pack.n_video), pngs):
        a, b = build(pack, f, fr).astype(int), cv2.imread(p).astype(int)
        diff += (a != b).reshape(-1, 3).sum(0)
        worst = max(worst, int(np.abs(a - b).max()))
        n += a.shape[0] * a.shape[1]
    print(f"CHECK {scene}: {len(pngs)} labelled frames rebuilt; pixels that differ from the training PNGs: "
          f"zone {100 * diff[0] / n:.4f} %, motion {100 * diff[1] / n:.4f} %, grey {100 * diff[2] / n:.4f} %; "
          f"largest difference {worst} (of 255)", flush=True)
    return diff, n


def main():
    import torch
    from models.experimental import attempt_load
    from utils.general import non_max_suppression

    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--check-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fused", default=MODELS["fused"], help="weights of the fused model ({scene} is filled in)")
    ap.add_argument("--nozone", default=MODELS["nozone"], help="weights of the no-zone model")
    ap.add_argument("--max-frames", type=int, default=None, help="only the first n frames (smoke test)")
    ap.add_argument("--only", choices=["fused", "nozone"], default=None, help="run only this model")
    ap.add_argument("--seed", type=int, default=0, help="seed offset of the models (0 = original runs, names unchanged)")
    opt = ap.parse_args()

    scene, video = opt.scene, f"{opt.video_dir}/{opt.scene}_rgb.mp4"
    suffix = f"_s{opt.seed}" if opt.seed else ""
    pack = Pack(opt.pack, scene)
    os.makedirs(opt.out, exist_ok=True)
    if opt.check_dir:
        check(pack, video, opt.check_dir, scene)

    device = torch.device(opt.device)
    half = device.type != "cpu"  # as test.py
    models = {}
    for name, path in (("fused", opt.fused), ("nozone", opt.nozone)):
        if opt.only and name != opt.only:
            continue
        path = path.format(scene=scene, suffix=suffix)
        print(f"MODEL {scene} {name}: {path}", flush=True)
        m = attempt_load(path, map_location=device)
        models[name] = (m.half() if half else m).eval()
    results = {name: [] for name in models}

    def run(batch):
        f_ids = [f for f, _ in batch]
        img = np.stack([b[:, :, ::-1].transpose(2, 0, 1) for _, b in batch])  # BGR to RGB, CHW
        x = torch.from_numpy(np.ascontiguousarray(img)).to(device)
        x = (x.half() if half else x.float()) / 255.0
        for name, m in models.items():
            xin = x
            if name == "nozone":  # zone = RGB channel 2; 0 inside the image, the letterbox border stays 114
                xin = x.clone()
                xin[:, 2, PAD[1]:SHAPE[0] - PAD[1], PAD[0]:SHAPE[1] - PAD[0]] = 0
            with torch.no_grad():
                out = non_max_suppression(m(xin, augment=False)[0], conf_thres=0.001, iou_thres=0.65, labels=[],
                                          multi_label=True)
            for f, det in zip(f_ids, out):
                det = det[det[:, 4] >= KEEP_CONF].float().cpu().numpy()
                if not len(det):
                    continue
                box = det[:, :4].copy()
                box[:, [0, 2]] = ((box[:, [0, 2]] - PAD[0]) * RGB_W / IMG_SIZE).clip(0, RGB_W)
                box[:, [1, 3]] = ((box[:, [1, 3]] - PAD[1]) * RGB_W / IMG_SIZE).clip(0, RGB_H)
                results[name].append(np.c_[np.full(len(det), f), box, det[:, 4]])

    n = pack.n_video if opt.max_frames is None else min(opt.max_frames, pack.n_video)
    chunks = [list(range(s, min(s + CHUNK, n))) for s in range(0, n, CHUNK)]
    t0, done, batch = time.time(), 0, []
    with Pool(opt.workers, initializer=_init, initargs=(opt.pack, scene, video)) as pool:
        for items in pool.imap(_chunk, chunks):
            for it in items:
                batch.append(it)
                if len(batch) == opt.batch_size:
                    run(batch)
                    batch = []
            done += len(items)
            if done % (CHUNK * 50) < CHUNK:
                print(f"{scene}: {done} / {pack.n_video} frames, {time.time() - t0:.0f} s", flush=True)
        if batch:
            run(batch)
    for name, rows in results.items():
        det = np.concatenate(rows) if rows else np.zeros((0, 6))
        np.savez_compressed(f"{opt.out}/{scene}_{name}{suffix}.npz", det=det, n_video=pack.n_video)
        print(f"RESULT {scene} {name}{suffix}: {len(det)} boxes (conf >= {KEEP_CONF}) on {len(np.unique(det[:, 0]))} of "
              f"{n} frames, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
