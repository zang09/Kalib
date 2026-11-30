#!/usr/bin/env bash
# Kalib eye-in-hand, 논문 Sec. III-D/IV-A1 재구현 (베이스 기준점, 10 x 1 s 무작위 방향 이동 @30 Hz, SQPnP 전체 프레임):
# Panda 벤치 장면 SCENE 의 손목 카메라.  사용: bash run_eih_paper.sh [SCENE=0] [SEED=0] [GPU=1] [OFFSET_DEG=0] [SPEED=0.15]
set -euo pipefail
SCENE=${1:-0}; SEED=${2:-0}; GPU=${3:-1}; OFFSET=${4:-0}; SPEED=${5:-0.15}
KALIB=$HOME/Workspace/RSS27/baselines/Kalib
RUN=/data0/haebeom/RSS27/kalib/bench_eih_paper/panda_seed${SEED}_dq${OFFSET}_v${SPEED}/s${SCENE}
source $HOME/Workspace/RSS27/UniHeC/outputs/s101/env.sh
CK=/data0/haebeom/RSS27/kalib/ckpts
ln -sfn $CK $KALIB/third_party/spatial_tracker/checkpoints
for f in ZoeD_M12_NK.pt dpt_beit_large_384.pt; do ln -sf $CK/zoe/$f $KALIB/third_party/spatial_tracker/models/monoD/zoeDepth/ckpts/$f; done
rm -rf $RUN; mkdir -p $RUN
D="docker run --rm --network host -u $(id -u):$(id -g) -e HOME=/tmp -e TORCH_HOME=/data0/haebeom/RSS27/kalib/torch_home \
   -e CUPY_CACHE_DIR=/data0/haebeom/RSS27/kalib/cupy_cache -e PYTHONPATH=/kalib -v $KALIB:/kalib"
T0=$(date +%s)
$D -w /kalib/unihec_adapter -v /data0/haebeom:/data0/haebeom -v $HOME/Workspace/RSS27/UniHeC/assets:/unihec/assets:ro kalib:cu121 \
   python make_sequence_eih_paper.py --scene $SCENE --seed $SEED --q-offset-deg $OFFSET --speed $SPEED --out $RUN 2>&1 \
   | grep -v -i "warn\|pkg_resources" | tee $RUN/render.log
T1=$(date +%s)
$D -w /kalib --gpus "\"device=$GPU\"" --shm-size 16g $MACHA_DOCKER_ARGS kalib:cu121 python unihec_adapter/run_kalib.py --run $RUN/wrist --paper-eih \
   > $RUN/wrist/kalib.log 2>&1
echo "s$SCENE wrist(paper EiH) $(grep RESULT $RUN/wrist/kalib.log) | container $(( $(date +%s) - T1 )) s | sequence $(( T1 - T0 )) s | total $(( $(date +%s) - T0 )) s" | tee $RUN/summary.txt
