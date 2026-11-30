#!/usr/bin/env bash
# Kalib on Galaxea R1 Pro (r1pro_sim.py :8775): head (EtH, 그리퍼 몸체 점) / left·right 손목 (EiH, 몸통 기준점 REF).
# 사용: bash run_r1pro.sh [SCENE=0] [CAMS=head,left,right] [FRAMES=100] [SEED=0] [GPU=1] [REF=base_x_h0.20]
set -euo pipefail
SCENE=${1:-0}; CAMS=${2:-head,left,right}; FRAMES=${3:-100}; SEED=${4:-0}; GPU=${5:-1}; REF=${6:-base_x_h0.20}
KALIB=$HOME/Workspace/RSS27/baselines/Kalib
RUN=/data0/haebeom/RSS27/kalib/bench_r1pro/f${FRAMES}_seed${SEED}_dq0/s${SCENE}
source $HOME/Workspace/RSS27/UniHeC/outputs/s101/env.sh
CK=/data0/haebeom/RSS27/kalib/ckpts
ln -sfn $CK $KALIB/third_party/spatial_tracker/checkpoints
for f in ZoeD_M12_NK.pt dpt_beit_large_384.pt; do ln -sf $CK/zoe/$f $KALIB/third_party/spatial_tracker/models/monoD/zoeDepth/ckpts/$f; done
mkdir -p $RUN
D="docker run --rm --network host -u $(id -u):$(id -g) -e HOME=/tmp -e TORCH_HOME=/data0/haebeom/RSS27/kalib/torch_home \
   -e CUPY_CACHE_DIR=/data0/haebeom/RSS27/kalib/cupy_cache -e PYTHONPATH=/kalib -v $KALIB:/kalib"
for c in ${CAMS//,/ }; do
  rm -rf $RUN/$c; T0=$(date +%s)
  $D -w /kalib/unihec_adapter -v /data0/haebeom:/data0/haebeom -v $HOME/Workspace/RSS27/UniHeC/data:/unihec/data:ro kalib:cu121 \
     python make_sequence_r1pro.py --scene $SCENE --cam $c --frames $FRAMES --seed $SEED --ref $REF --out $RUN 2>&1 | grep -v Warn | tee $RUN/render_$c.log
  T1=$(date +%s)
  $D -w /kalib --gpus "\"device=$GPU\"" --shm-size 8g $MACHA_DOCKER_ARGS kalib:cu121 python unihec_adapter/run_kalib.py --run $RUN/$c > $RUN/$c/kalib.log 2>&1
  echo "s$SCENE $c $(grep RESULT $RUN/$c/kalib.log) | container $(( $(date +%s) - T1 )) s | sequence $(( T1 - T0 )) s | total $(( $(date +%s) - T0 )) s" | tee -a $RUN/summary.txt
done
