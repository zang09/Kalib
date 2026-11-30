#!/usr/bin/env bash
# Kalib Panda 10 장면 본 실행 (설정 (a)): 장면마다 외부 CAMS(기본 2대: 서버 카메라 3s, 3s+1) + 손목 시퀀스 생성(직렬, 장면 서버) -> Kalib (GPU 하나, 다음 장면 생성과 겹침).
# 사용: KALIB_SIM_URL=http://127.0.0.1:8784 bash panda10.sh [SCENES="1 2 ... 9"] [GPU=1]
# (8784: 공용 8774 와 같은 인자의 복제 서버 kalib-bench-f2f85, GPU 1; 렌더 동일 확인)
set -uo pipefail
SCENES=${1:-"0 1 2 3 4 5 6 7 8 9"}; GPU=${2:-1}; CAMS=${CAMS:-0,1}   # the bench: two external cameras per scene (2026-11-30)
KALIB=$HOME/Workspace/RSS27/baselines/Kalib
OUT=${OUT:-/data0/haebeom/RSS27/kalib/panda10_nocam}   # scene server without camera hardware on the hand (2026-11-29); panda10: with the bracket
source $HOME/Workspace/RSS27/UniHeC/outputs/s101/env.sh
mkdir -p $OUT
D="docker run --rm --network host -u $(id -u):$(id -g) -e HOME=/tmp -e OMP_NUM_THREADS=8 -e KALIB_SIM_URL=${KALIB_SIM_URL:-http://127.0.0.1:8774} -e TORCH_HOME=/data0/haebeom/RSS27/kalib/torch_home \
   -e CUPY_CACHE_DIR=/data0/haebeom/RSS27/kalib/cupy_cache -e PYTHONPATH=/kalib -v $KALIB:/kalib -v /data0/haebeom:/data0/haebeom \
   -v $HOME/Workspace/RSS27/UniHeC/assets:/unihec/assets:ro"
ETH="--speeds 0.45,0.3,0.2 --box 0.6"
EIH="--speed 0.45 --box 0.6 --ref-surface --ref-z 0.01"
kalib_queue() {                       # 생성이 끝난 장면부터 차례로 Kalib
  for s in $SCENES; do
    R=$OUT/s$s
    until [ -f $R/gen.done ]; do sleep 20; done
    for c in $(echo $CAMS | sed "s/\([0-9]\)/cam\1/g; s/,/ /g") wrist; do
      if [ ! -f $R/$c/sequence_meta.json ]; then echo "s$s $c: 시퀀스 없음 (생성 실패)" >> $OUT/log.txt; continue; fi
      t=$(date +%s)
      $D -w /kalib --gpus "\"device=$GPU\"" --shm-size 16g $MACHA_DOCKER_ARGS kalib:cu121 python unihec_adapter/run_kalib.py --run $R/$c > $R/$c/kalib.log 2>&1
      echo "s$s $c $(grep RESULT $R/$c/kalib.log || tail -1 $R/$c/kalib.log) | container $(( $(date +%s) - t )) s" >> $OUT/log.txt
    done
  done
  echo "all done" >> $OUT/log.txt
}
kalib_queue &
for s in $SCENES; do
  R=$OUT/s$s; rm -rf $R; mkdir -p $R
  t=$(date +%s)
  $D -w /kalib/unihec_adapter kalib:cu121 python make_sequence_eth_paper.py --scene $s --cams $CAMS $ETH --out $R 2>&1 | grep -v -i "warn\|pkg_resources" > $R/render_eth.log
  t2=$(date +%s)
  $D -w /kalib/unihec_adapter kalib:cu121 python make_sequence_eih_paper.py --scene $s $EIH --out $R 2>&1 | grep -v -i "warn\|pkg_resources" > $R/render_eih.log
  echo "s$s sequences: eth $(( t2 - t )) s, wrist $(( $(date +%s) - t2 )) s" >> $OUT/log.txt
  touch $R/gen.done
done
wait
