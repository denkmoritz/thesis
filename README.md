# Detecting the Invisible

Code of the master's thesis _Detecting the Invisible: Detection and Tracking of Tiny Insects in
Complex Wildlife Environments_. A DVS detection is turned into a zone in the RGB image (stereo
calibration + epipolar geometry). The zone, a motion map and the grey RGB frame are the input of
a fused RGB detector (YOLOv7). The insects are then tracked in the DVS and the RGB video.

## Setup

```bash
python3.13 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

All scripts run from the repository root as modules (`python -m thesis.<...>`) and write to
`results/`. Training runs on the PALMA cluster (slurm), see [Training](#training-on-palma).
The figures need a LaTeX installation (matplotlib `usetex`).
`calibration_per_day/triggers` and `e2v_frames` (appendix only) need [OpenEB 5.2.0](https://github.com/prophesee-ai/openeb)
and read the recordings from `/data` (Docker mount, see their docstrings).

## Data

Paths are set in `thesis/config.py`; each one can be overridden with an environment variable.

| What                                                                                                       | Where (default)                 | Source                                                                                                                                                                           |
| ---------------------------------------------------------------------------------------------------------- | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Six scenes: `<scene>_rgb.mp4`, `<scene>_dvs.mp4`, `<scene>_annotation.csv`, `<scene>.h5`, masks of scene 6 | `data/dataset/`                 | [Dataset](https://datastore.uni-muenster.de/records/83zxa-nhx95) of Gebauer et al. (WACV 2024, [doi:10.1109/WACV57701.2024.00700](https://doi.org/10.1109/WACV57701.2024.00700)) |
| Stereo calibration recording (`dvs.mp4`, `rgb.mp4`)                                                        | `data/ictrap-2022-calibration/` | Gebauer et al., on request                                                                                                                                                       |
| Board recordings of the recording days (appendix only)                                                     | `data/calibration_days/`        | Gebauer et al., on request                                                                                                                                                       |
| My RGB labels (`labels/rgb/labels/<scene>_frame_NNNNNN.txt`) and dense clip labels                         | `labels/`                       | this repository                                                                                                                                                                  |

Scene 6 is published as `*_filtered*`; link it under the plain names:

```bash
cd data/dataset
ln -s 6_h-h-h_rgb_filtered.mp4 6_h-h-h_rgb.mp4
ln -s 6_h-h-h_dvs_filtered.mp4 6_h-h-h_dvs.mp4
ln -s 6_h-h-h_filtered_annotation.csv 6_h-h-h_annotation.csv
```

The images of the labels are rebuilt from the videos (byte-identical to the labelled ones):
`python -m thesis.data.extract_label_frames`.

## Pipeline (run in this order)

`P` = on PALMA. Predictions and logs copied back from PALMA go to `results/runs/<prefix>/<run name>/`.

| #   | Step                                                                         | Script                                                                                                                                                                                                                    |
| --- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Label images                                                                 | `data/extract_label_frames`                                                                                                                                                                                               |
| 2   | Stereo calibration and check                                                 | `calibration/stereo_calibration`, `calibration/check_calibration`                                                                                                                                                         |
| 3   | Data and sync checks                                                         | `data/dataset`, `data/scene6`                                                                                                                                                                                             |
| 4   | Rectification, row offset, epipolar line, depth range, zone                  | `zones/rectification`, `zones/row_offset`, `zones/epipolar_line`, `zones/depth_range`, `zones/zone`                                                                                                                       |
| 5   | Label-free row correction, final zones (+ reference without training)        | `zones/row_correction`, `zones/final_zones`                                                                                                                                                                               |
| 6   | DVS detector: dataset, training (P), scoring                                 | `dvs_detector/build_dataset` → `palma/train_dvs_yolov7*.slurm` → `dvs_detector/score`                                                                                                                                     |
| 7   | Fused RGB detector with human zones: dataset, boxes B, training (P), scoring | `fused_detector/build_dataset`, `fused_detector/label_free_boxes` → `palma/train_fused_human_zones*.slurm`, `palma/train_fused_no_zone_seeds.slurm` → `fused_detector/score_human_zones`                                  |
| 8   | Semi-automatic chain: zones from the DVS detector, training (P), scoring     | `zones/detector_zones` → `palma/train_fused_yolov7_zones*.slurm` → `fused_detector/score_zone_sources`                                                                                                                    |
| 9   | Does the zone help? (decision rule over three seeds), DVS alone vs fusion    | `fused_detector/zone_gain`, `fused_detector/dvs_vs_fusion`                                                                                                                                                                |
| 10  | DVS tracking: tracker, settings, reference IDs, scores, joining              | `tracking/tracker`, `tracking/choose_settings`, `tracking/reference_ids`, `tracking/scores`, `tracking/joining`                                                                                                           |
| 11  | RGB tracking: IDs, detections on every frame (P), trackers, dense clips      | `tracking/rgb_reference_ids`, `tracking/rgb_all_frames_prepare` → `palma/detect_rgb_all_frames*.slurm` → `tracking/rgb_all_frames_check`, `tracking/rgb_tracking`, `tracking/dense_labels_check`, `tracking/dense_scores` |
| 12  | Seeds 1, 2: steps 10–11 with `--seed 1` / `--seed 2`, then the seed rule     | `tracking/over_seeds`                                                                                                                                                                                                     |
| 13  | Tracking videos                                                              | `tracking/videos`                                                                                                                                                                                                         |
| 14  | Figures and tables                                                           | `figures/*` → `notebooks/*.ipynb`; `tables/*`                                                                                                                                                                             |

## Experiments behind the design decisions

| Thesis section                                             | Question                                           | Script (`thesis/experiments/`)                                                                                                      |
| ---------------------------------------------------------- | -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Methods: Recordings                                        | Real frame rate of scene 3?                        | `data_checks/frame_rate`                                                                                                            |
| Methods: Synchronization and Timing                        | Which DVS frame belongs to an RGB frame?           | `data_checks/trigger_timing`, `zones/human_zone_frames`                                                                             |
| Methods: Test Frames                                       | How many labels lie outside the DVS field of view? | `data_checks/labels_outside_dvs_view`                                                                                               |
| Methods: Zone Along the Line                               | How long does the zone need to be?                 | `zones/zone_length`, `zones/short_zones`, `zones/short_zones_trained`                                                               |
| Methods: The Motion Map                                    | Which motion map marks the insect?                 | `motion/compare_motion_maps`                                                                                                        |
| Methods: Training Boxes                                    | Size of boxes B; how many lie on an insect?        | `training_boxes/box_size`, `training_boxes/boxes_on_insects`                                                                        |
| Methods: Choosing the Settings                             | Is the tracker grid wide enough?                   | `tracking/wider_grid`                                                                                                               |
| Methods: Joining Broken Tracks                             | Joining vs a longer tracker gap                    | `tracking/longer_gap`                                                                                                               |
| Methods: Scoring Tracks                                    | motmetrics vs TrackEval                            | `tracking/motmetrics_vs_trackeval`                                                                                                  |
| Results: Detector Versions                                 | YOLOv7 vs YOLOv8l vs YOLO11l as DVS detector       | `dvs_detector/yolo_versions` (+ `palma/train_dvs_ultralytics.*`)                                                                    |
| Results: How Good the DVS Detector Has to Be               | Simulated DVS errors                               | `dvs_detector/degradation`                                                                                                          |
| Results: What Each Input Adds                              | Channel test                                       | `input_channels/build_datasets` (+ `palma/train_input_channels*.slurm`)                                                             |
| Results: Does the Zone Help?                               | Why detector zones hold fewer labels               | `zones/zone_coverage`                                                                                                               |
| Results: Does the Zone Help?; Appendix: Detection Details  | Frames without insects; zones from other DVS seeds | `empty_frames/build_dataset`, `empty_frames/score` (+ `palma/test_empty_frames.slurm`); `palma/train_fused_yolov8l_dvs_seeds.slurm` |
| Appendix: Tracking Details                                 | Zones from the tracker                             | `tracking/tracker_zones` (+ `palma/train_fused_tracker_zones_seeds.slurm`)                                                          |
| Appendix: Row Correction and Calibration per Recording Day | Does a per-day calibration remove the row offset?  | `calibration_per_day/*` (needs OpenEB 5.2.0)                                                                                        |

## Names in the code

| Code                           | Thesis                                                                                               |
| ------------------------------ | ---------------------------------------------------------------------------------------------------- |
| boxes `A` / `B2`               | training boxes A (human labels) / B (label-free)                                                     |
| fused input                    | grey RGB frame + motion map + zone (3 channels)                                                      |
| `m3` / `m3d` / `m3v8` / `m3t`  | runs of the fused detector with zones from the human DVS annotation / YOLOv7 / YOLOv8l / the tracker |
| `nozone`, `nomotion`, `nogrey` | one input channel set to zero                                                                        |
| `_s1`, `_s2`                   | seeds 1 and 2 (seed 0 has no suffix)                                                                 |
| `carried`                      | DVS tracks carried into the RGB video                                                                |

## Training on PALMA

- YOLOv7: `git clone https://github.com/WongKinYiu/yolov7` (commit `a207844b1ce82d204ab36d87d496728d3d2348e7`), COCO weights `yolov7.pt` in `weights/`,
  modules `palma/2024a GCC/13.3.0 OpenMPI/5.0.3 PyTorch/2.7.1-CUDA-12.6.0`. In the YOLOv7 root run
  `palma/patch_weights_only.sh` (PyTorch ≥ 2.6), then copy `palma/yolov7_zone_fusion.py` as `zone_fusion.py`
  together with `apply_zone_hooks.py`, `train_seed.py`, `test_zone.py` and `thesis/tracking/rgb_all_frames.py`
  into the YOLOv7 root and run `python3 apply_zone_hooks.py`.
- Ultralytics (YOLOv8l, YOLO11l): venv with `ultralytics==8.3.40` on top of the PyTorch module;
  `palma/train_dvs_ultralytics.py`.
- Training sets are written locally to `work/` and copied to `$PALMA_DATA` (`/scratch/tmp/$USER/data`)
  with rsync; each `.slurm` file states its inputs, array layout and outputs in its header.

## License

The code and the labels in this repository are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see `LICENSE.md`), © 2026 Moritz Denk. The
dataset of Gebauer et al., YOLOv7 and Ultralytics are not part of this repository and keep their own licenses.
