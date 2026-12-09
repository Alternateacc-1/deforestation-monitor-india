#!/usr/bin/env bash
# All Singrauli maps, one predict_map.py call after the other (one heavy job at a time).
# Run from the repository root with the environment active.
set -e
# Phase 1 model files (strip, CV and retrained models are not released), so no hash check
PREDICT="scripts/predict/predict_map.py --phase1"
for season in t1 t2; do
    # primary maps
    python $PREDICT singrauli $season unet_deployed unet_all_seed0_v2 unet_all_seed1_v2 unet_all_seed2_v2
    python $PREDICT singrauli $season lgbm_all lgbm_all_v2
    python $PREDICT singrauli $season ndvi_all ndvi_all_v2
    # strip models: each seed, then the mean of the 3 seeds
    for scheme in honest leaky_tiles leaky_overlap; do
        for seed in 0 1 2; do
            python $PREDICT singrauli $season ${scheme}_seed$seed unet_${scheme}_seed${seed}_v2
        done
        python $PREDICT singrauli $season ${scheme}_mean \
            unet_${scheme}_seed0_v2 unet_${scheme}_seed1_v2 unet_${scheme}_seed2_v2
    done
    # CV fold models (seed 0), one by one and their mean
    for k in 0 1 2 3; do
        python $PREDICT singrauli $season cv${k} unet_cv${k}_seed0_v2
    done
    python $PREDICT singrauli $season cv_mean unet_cv0_seed0_v2 unet_cv1_seed0_v2 unet_cv2_seed0_v2 unet_cv3_seed0_v2
done
echo "all maps done"
