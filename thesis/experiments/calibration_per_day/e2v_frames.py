"""
Grey DVS frames with Prophesee's events-to-video (E2V) model, one per RGB exposure (from triggers.py).

--continuous: use all events up to the exposure end (needed for the 1 ms exposures of 27/28 Oct).
Frame i of the output belongs to RGB frame i.

Output: results/experiments/calibration_per_day/frames/<rec>/dvs_e2v/NNNNN.png
Needs OpenEB 5.2.0 with the Core ML module and its pretrained E2V model, e.g.:
  docker run --rm -v "$PWD/data/calibration_days":/data:ro -v "$PWD":/work -w /work \
    <OpenEB 5.2.0 image> python -m thesis.experiments.calibration_per_day.e2v_frames 2022-10-04_16-18-06 [--limit N]
"""

import argparse
import os
import time

import cv2
import numpy as np
import torch
from metavision_core.event_io import RawReader
from metavision_core_ml.event_to_video.lightning_model import EventToVideoLightningModel
from metavision_core_ml.preprocessing.event_to_tensor_torch import event_cd_to_torch, event_volume
from metavision_core_ml.utils.torch_ops import normalize_tiles

SRC = "/data"
OUT_DIR = "results/experiments/calibration_per_day/frames"
CKPT = "/opt/openeb/sdk/modules/core_ml/models/e2v.ckpt"
N_PREVIEW = 6


def read_frame(path, index):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return frame if ok else None


def preview(rec, out, i, grey):
    h = 360
    tiles = [cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)]
    for cam in ("dvs", "rgb"):
        f = read_frame(f"{SRC}/{rec}_{cam}.mp4", i)
        tiles.append(f if f is not None else np.zeros_like(tiles[0]))
    tiles = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h), interpolation=cv2.INTER_AREA) for t in tiles]
    img = np.hstack(tiles)
    cv2.putText(img, f"frame {i}: E2V (this step) | old {rec}_dvs.mp4 | RGB", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(f"{out}/preview_{i:05d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--limit", type=int, default=0, help="only the first N exposures (timing test)")
    ap.add_argument("--continuous", action="store_true", help="use all events up to each exposure end")
    args = ap.parse_args()
    rec = args.rec
    base = f"{OUT_DIR}/{rec}"
    out = f"{base}/dvs_e2v"
    os.makedirs(out, exist_ok=True)
    exp = np.load(f"{base}/exposures.npy")
    if args.limit:
        exp = exp[:args.limit]
    picks = set(np.linspace(0, len(exp) - 1, N_PREVIEW).astype(int).tolist())

    torch.set_num_threads(os.cpu_count())
    model = EventToVideoLightningModel.load_from_checkpoint(CKPT)  # loads to CPU
    model.eval()
    nbins = model.hparams.event_volume_depth

    reader = RawReader(f"{SRC}/{rec}.raw")  # same time shifting as the EventsIterator of experiments/calibration_per_day/triggers.py
    height, width = reader.get_size()
    n_ev, t0 = [], time.time()
    with torch.no_grad():
        for i, (ts, te) in enumerate(exp):
            if args.continuous and i:
                ts = reader.current_time
            elif ts > reader.current_time:
                reader.load_delta_t(int(ts - reader.current_time))  # events between exposures: dropped
            events = reader.load_delta_t(int(te - ts))
            n_ev.append(events.size)
            if events.size:
                ev = event_cd_to_torch(events)
                start = torch.FloatTensor([ts]).view(1)
                dur = torch.FloatTensor([te - ts]).view(1)
                vol = event_volume(ev, 1, height, width, start, dur, nbins, "bilinear")
            else:
                vol = torch.zeros((1, nbins, height, width))
            state = model.model(vol.view(1, 1, nbins, height, width))
            grey = normalize_tiles(model.model.predict_gray(state).view(1, 1, height, width)).view(height, width)
            grey = np.uint8(grey.numpy() * 255)
            cv2.imwrite(f"{out}/{i:05d}.png", grey)
            if i in picks:
                preview(rec, base, i, grey)
            if i % 100 == 0 or i == len(exp) - 1:
                print(f"  {i + 1}/{len(exp)}  {events.size:,} events  {(time.time() - t0) / (i + 1):.2f} s/frame",
                      flush=True)
    n_ev = np.array(n_ev)
    print(f"{rec}: {len(exp)} E2V frames in {out}; events per exposure median {np.median(n_ev):,.0f}, "
          f"min {n_ev.min():,}, frames without events {np.sum(n_ev == 0)}")


if __name__ == "__main__":
    main()
