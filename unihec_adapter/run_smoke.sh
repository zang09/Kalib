#!/usr/bin/env bash
# Kalib 벤치 조건 실행: Panda 벤치 장면 SCENE 의 외부 카메라 CAMS (서버 장면 3*SCENE+k), 같은 궤적 FRAMES 프레임,
# 로봇은 q + dq 로 렌더 (Kalib 은 q; 기본 OFFSET=0 이면 dq = 0), 추적점 POINT(body|tcp), oracle click.
# 사용: bash run_smoke.sh [SCENE=0] [CAMS=0,1,2] [POINT=body] [FRAMES=100] [SEED=0] [GPU=1] [OFFSET_DEG=0]
set -euo pipefail
SCENE=${1:-0}; CAMS=${2:-0,1,2}; POINT=${3:-body}; FRAMES=${4:-100}; SEED=${5:-0}; GPU=${6:-1}; OFFSET=${7:-0}
KALIB=$HOME/Workspace/RSS27/baselines/Kalib
RUN=/data0/haebeom/RSS27/kalib/bench/${POINT}_f${FRAMES}_seed${SEED}_dq${OFFSET}/s${SCENE}
source $HOME/Workspace/RSS27/UniHeC/outputs/s101/env.sh
CK=/data0/haebeom/RSS27/kalib/ckpts                                 # 체크포인트(/data0) 링크
ln -sfn $CK $KALIB/third_party/spatial_tracker/checkpoints
for f in ZoeD_M12_NK.pt dpt_beit_large_384.pt; do ln -sf $CK/zoe/$f $KALIB/third_party/spatial_tracker/models/monoD/zoeDepth/ckpts/$f; done
rm -rf $RUN; mkdir -p $RUN
D="docker run --rm --network host -u $(id -u):$(id -g) -e HOME=/tmp -e TORCH_HOME=/data0/haebeom/RSS27/kalib/torch_home \
   -e CUPY_CACHE_DIR=/data0/haebeom/RSS27/kalib/cupy_cache -e PYTHONPATH=/kalib -v $KALIB:/kalib"
T0=$(date +%s.%N)
$D -w /kalib/unihec_adapter -v /data0/haebeom:/data0/haebeom kalib:cu121 python make_sequence.py --scene $SCENE --cams $CAMS \
   --point $POINT --frames $FRAMES --seed $SEED --q-offset-deg $OFFSET --out $RUN 2>&1 | tee $RUN/render.log
T1=$(date +%s.%N)
for k in ${CAMS//,/ }; do
  t=$(date +%s.%N)
  $D -w /kalib --gpus "\"device=$GPU\"" --shm-size 8g $MACHA_DOCKER_ARGS kalib:cu121 python unihec_adapter/run_kalib.py \
     --run $RUN/cam$k > $RUN/cam$k/kalib.log 2>&1
  echo "s$SCENE cam$k $(grep RESULT $RUN/cam$k/kalib.log) | container $(echo "$(date +%s.%N) - $t" | bc | cut -d. -f1) s" | tee -a $RUN/summary.txt
done
echo "render $(echo "$T1 - $T0" | bc | cut -d. -f1) s (all cams), total $(echo "$(date +%s.%N) - $T0" | bc | cut -d. -f1) s" | tee -a $RUN/summary.txt
