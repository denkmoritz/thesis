"""
Zone fusion for YOLOv7 (runs on PALMA): multiply (zone scales the RGB channels) or concat (zone as 4th channel).

Copy to the YOLOv7 root as zone_fusion.py and apply the hooks with apply_zone_hooks.py.
Self-contained: no imports from this repository.
"""

import os

import numpy as np

ZONE_SUBDIR = "zones"
MODES = ("multiply", "concat", "off")


def zone_path_for_image(image_path):
    """images/{split}/{stem}.jpg -> zones/{split}/{stem}.png (as YOLOv7 derives label paths)."""
    parts = image_path.replace(os.sep, "/").split("/")
    try:
        index = len(parts) - 1 - parts[::-1].index("images")
    except ValueError:
        raise ValueError(f"Image path has no 'images' component: {image_path}")
    parts[index] = ZONE_SUBDIR
    stem = os.path.splitext(parts[-1])[0]
    parts[-1] = f"{stem}.png"
    return "/".join(parts)


def load_zone(image_path, shape_hw, missing_ok=False):
    """Zone map as float32 in [0, 1], resized to the image. A missing file raises (wrong zones path) unless missing_ok=True (all-ones map)."""
    import cv2

    path = zone_path_for_image(image_path)
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        if missing_ok:
            return np.ones(shape_hw, dtype=np.float32)
        raise FileNotFoundError(f"Missing zone map: {path}")
    zone = raw.astype(np.float32) / 255.0
    if zone.shape[:2] != tuple(shape_hw):
        zone = cv2.resize(
            zone, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_LINEAR
        )
    return zone


def fuse(image_hwc, zone_hw, mode):
    """Apply the zone to an HWC image. Called in load_image() before augmentation, so later transforms move the zone with its pixels."""
    if mode == "off" or zone_hw is None:
        return image_hwc
    if mode == "multiply":
        weighted = image_hwc.astype(np.float32) * zone_hw[..., None]
        if np.issubdtype(image_hwc.dtype, np.integer):
            weighted = np.rint(weighted)
        return weighted.astype(image_hwc.dtype)
    if mode == "concat":
        channel = (zone_hw * 255.0).astype(image_hwc.dtype)[..., None]
        return np.concatenate([image_hwc, channel], axis=2)
    raise ValueError(f"Unknown fusion mode: {mode!r} (expected one of {MODES})")


def to_rgb_chw(image_hwc):
    """BGR(+zone) HWC -> RGB(+zone) CHW. Only the colour channels are reversed (YOLOv7's img[:, :, ::-1] would move the zone to channel 0)."""
    order = [2, 1, 0] + list(range(3, image_hwc.shape[2]))
    return image_hwc[:, :, order].transpose(2, 0, 1)


def input_channels(mode):
    return 4 if mode == "concat" else 3


def expand_first_conv_to_4ch(src_weights, dst_weights, device="cpu"):
    """Grow a checkpoint's stem convolution from 3 to 4 channels.

    The new channel's weights start at zero, so training starts from the pretrained model
    and learns how much to use the zone. weights_only=False: the checkpoints pickle full models.

        python zone_fusion.py --expand weights/yolov7.pt weights/yolov7_4ch.pt
    """
    import torch

    checkpoint = torch.load(src_weights, map_location=device, weights_only=False)
    model = checkpoint["model"]

    stem = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d) and module.in_channels == 3:
            stem = module
            break
    if stem is None:
        raise RuntimeError(
            "No Conv2d with in_channels=3 found; the stem layer may already "
            "have been expanded."
        )

    old = stem.weight.data
    extra = torch.zeros_like(old[:, :1])
    stem.weight = torch.nn.Parameter(torch.cat([old, extra], dim=1))
    stem.in_channels = 4

    torch.save(checkpoint, dst_weights)
    print(f"stem {tuple(old.shape)} -> {tuple(stem.weight.data.shape)}")
    print(f"wrote {dst_weights}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expand", nargs=2, metavar=("SRC", "DST"),
                        help="expand a checkpoint's stem conv from 3 to 4 channels")
    args = parser.parse_args()
    if args.expand:
        expand_first_conv_to_4ch(*args.expand)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
