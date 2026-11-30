#!/usr/bin/env bash
# Kalib eye-in-hand (논문 Sec. III-D: 베이스 기준점 추적 + PnP -> T^CE): Panda 벤치 장면 SCENE 의 손목 카메라.
# 사용: bash run_eih.sh [SCENE=0] [FRAMES=100] [SEED=0] [GPU=1] [OFFSET_DEG=0]
set -euo pipefail
SCENE=${1:-0}; FRAMES=${2:-100}; SEED=${3:-0}; GPU=${4:-1}; OFFSET=${5:-0}
KALIB=$HOME/Workspace/RSS27/baselines/Kalib
RUN=/data0/haebeom/RSS27/kalib/bench_eih/panda_f${FRAMES}_seed${SEED}_dq${OFFSET}/s${SCENE}
source $HOME/Workspace/RSS27/UniHeC/outputs/s101/env.sh
CK=/data0/haebeom/RSS27/kalib/ckpts
ln -sfn $CK $KALIB/third_party/spatial_tracker/checkpoints
for f in ZoeD_M12_NK.pt dpt_beit_large_384.pt; do ln -sf $CK/zoe/$f $KALIB/third_party/spatial_tracker/models/monoD/zoeDepth/ckpts/$f; done
rm -rf $RUN; mkdir -p $RUN
D="docker run --rm --network host -u $(id -u):$(id -g) -e HOME=/tmp -e TORCH_HOME=/data0/haebeom/RSS27/kalib/torch_home \
   -e CUPY_CACHE_DIR=/data0/haebeom/RSS27/kalib/cupy_cache -e PYTHONPATH=/kalib -v $KALIB:/kalib"
T0=$(date +%s)
$D -w /kalib/unihec_adapter -v /data0/haebeom:/data0/haebeom -v $HOME/Workspace/RSS27/UniHeC/assets:/unihec/assets:ro kalib:cu121 \
   python make_sequence_eih.py --scene $SCENE --frames $FRAMES --seed $SEED --q-offset-deg $OFFSET --out $RUN 2>&1 | grep -v Warn | tee $RUN/render.log
T1=$(date +%s)
$D -w /kalib --gpus "\"device=$GPU\"" --shm-size 8g $MACHA_DOCKER_ARGS kalib:cu121 python unihec_adapter/run_kalib.py --run $RUN/wrist > $RUN/wrist/kalib.log 2>&1
echo "s$SCENE wrist $(grep RESULT $RUN/wrist/kalib.log) | container $(( $(date +%s) - T1 )) s | sequence $(( T1 - T0 )) s | total $(( $(date +%s) - T0 )) s" | tee $RUN/summary.txt
