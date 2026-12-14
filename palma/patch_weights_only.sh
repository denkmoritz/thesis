#!/bin/bash
# PyTorch >= 2.6 loads checkpoints with weights_only=True by default, which YOLOv7's
# checkpoints do not support. Run once in the YOLOv7 root, before apply_zone_hooks.py.
set -euo pipefail
sed -i 's/torch\.load(weights, map_location=device)/torch.load(weights, map_location=device, weights_only=False)/g' train.py train_aux.py
sed -i "s/torch\.load(weights)\.get/torch.load(weights, weights_only=False).get/" train_aux.py
sed -i 's/torch\.load(last)/torch.load(last, weights_only=False)/' utils/aws/resume.py
sed -i 's/torch\.load(cache_path)/torch.load(cache_path, weights_only=False)/' utils/datasets.py
sed -i "s/torch\.load(f, map_location=torch\.device('cpu'))/torch.load(f, map_location=torch.device('cpu'), weights_only=False)/" utils/general.py
sed -i 's/torch\.load(w, map_location=map_location)/torch.load(w, map_location=map_location, weights_only=False)/' models/experimental.py
sed -i "s|torch\.load('weights/resnet101\.pt', map_location=device)|torch.load('weights/resnet101.pt', map_location=device, weights_only=False)|" detect.py
sed -i "s/torch\.load(fname, map_location=torch\.device('cpu'))/torch.load(fname, map_location=torch.device('cpu'), weights_only=False)/" hubconf.py
sed -i "s/torch\.load(path_or_model, map_location=torch\.device('cpu'))/torch.load(path_or_model, map_location=torch.device('cpu'), weights_only=False)/" hubconf.py
