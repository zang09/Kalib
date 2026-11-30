#!/usr/bin/env bash
# Kalib EtH: 논문 IV-A1 동작(301 프레임) + 그리퍼 몸체 표면 추적점, 공개 코드 PnP. 사용: bash run_eth_paper.sh [SCENE=0] [CAMS=0,1,2] [SEED=0] [GPU=1]
set -euo pipefail
SCENE=${1:-0}; CAMS=${2:-0,1,2}; SEED=${3:-0}; GPU=${4:-1}
KALIB=$HOME/Workspace/RSS27/baselines/Kalib
RUN=/data0/haebeom/RSS27/kalib/bench_eth_paper/surface_seed${SEED}_dq0/s${SCENE}
source $HOME/Workspace/RSS27/UniHeC/outputs/s101/env.sh
CK=/data0/haebeom/RSS27/kalib/ckpts
ln -sfn $CK $KALIB/third_party/spatial_tracker/checkpoints
for f in ZoeD_M12_NK.pt dpt_beit_large_384.pt; do ln -sf $CK/zoe/$f $KALIB/third_party/spatial_tracker/models/monoD/zoeDepth/ckpts/$f; done
rm -rf $RUN; mkdir -p $RUN
D="docker run --rm --network host -u $(id -u):$(id -g) -e HOME=/tmp -e TORCH_HOME=/data0/haebeom/RSS27/kalib/torch_home \
   -e CUPY_CACHE_DIR=/data0/haebeom/RSS27/kalib/cupy_cache -e PYTHONPATH=/kalib -v $KALIB:/kalib -v /data0/haebeom:/data0/haebeom"
$D -w /kalib/unihec_adapter -v $HOME/Workspace/RSS27/UniHeC/assets:/unihec/assets:ro kalib:cu121 \
   python make_sequence_eth_paper.py --scene $SCENE --cams $CAMS --seed $SEED --out $RUN 2>&1 | grep -v -i "warn\|pkg_resources" | tee $RUN/render.log
for k in ${CAMS//,/ }; do
  t=$(date +%s)
  $D -w /kalib --gpus "\"device=$GPU\"" --shm-size 16g $MACHA_DOCKER_ARGS kalib:cu121 python unihec_adapter/run_kalib.py --run $RUN/cam$k > $RUN/cam$k/kalib.log 2>&1
  echo "s$SCENE cam$k $(grep RESULT $RUN/cam$k/kalib.log) | container $(( $(date +%s) - t )) s" | tee -a $RUN/summary.txt
done
