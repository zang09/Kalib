#!/usr/bin/env bash
# Kalib 설정 하나를 Panda 장면 0 의 외부 3 + 손목에: 시퀀스 생성(직렬) 후 Kalib (공개 코드 PnP), OMP_NUM_THREADS=8.
# 사용: bash run_setting.sh NAME GPU "ETH_ARGS|none|existing" "EIH_ARGS|none" "KALIB_ARGS"
set -euo pipefail
NAME=$1; GPU=$2; ETH=$3; EIH=$4; KA=${5:-}
KALIB=$HOME/Workspace/RSS27/baselines/Kalib
RUN=/data0/haebeom/RSS27/kalib/tune/$NAME
source $HOME/Workspace/RSS27/UniHeC/outputs/s101/env.sh
mkdir -p $RUN
D="docker run --rm --network host -u $(id -u):$(id -g) -e HOME=/tmp -e OMP_NUM_THREADS=8 -e TORCH_HOME=/data0/haebeom/RSS27/kalib/torch_home \
   -e CUPY_CACHE_DIR=/data0/haebeom/RSS27/kalib/cupy_cache -e PYTHONPATH=/kalib -v $KALIB:/kalib -v /data0/haebeom:/data0/haebeom \
   -v $HOME/Workspace/RSS27/UniHeC/assets:/unihec/assets:ro"
CAMS=""
if [ "$ETH" = "existing" ]; then CAMS="cam0 cam1 cam2"; fi
if [ "$ETH" != "none" ] && [ "$ETH" != "existing" ]; then
  t=$(date +%s)
  $D -w /kalib/unihec_adapter kalib:cu121 python make_sequence_eth_paper.py --scene 0 --cams 0,1,2 $ETH --out $RUN 2>&1 | grep -v -i "warn\|pkg_resources" > $RUN/render_eth.log || true
  echo "eth sequences $(( $(date +%s) - t )) s" >> $RUN/summary.txt; CAMS="cam0 cam1 cam2"
fi
if [ "$EIH" != "none" ]; then
  t=$(date +%s)
  $D -w /kalib/unihec_adapter kalib:cu121 python make_sequence_eih_paper.py --scene 0 $EIH --out $RUN 2>&1 | grep -v -i "warn\|pkg_resources" > $RUN/render_eih.log || true
  echo "wrist sequence $(( $(date +%s) - t )) s" >> $RUN/summary.txt; CAMS="$CAMS wrist"
fi
for c in $CAMS; do
  t=$(date +%s)
  $D -w /kalib --gpus "\"device=$GPU\"" --shm-size 16g $MACHA_DOCKER_ARGS kalib:cu121 python unihec_adapter/run_kalib.py --run $RUN/$c $KA > $RUN/$c/kalib.log 2>&1 || true
  echo "$c $(grep RESULT $RUN/$c/kalib.log || tail -1 $RUN/$c/kalib.log) | container $(( $(date +%s) - t )) s" >> $RUN/summary.txt
done
echo done >> $RUN/summary.txt
