#!/usr/bin/env bash
# Kalib on Galaxea R1 Pro (r1pro_sim.py :8775): head (EtH, 그리퍼 몸체 점) / left·right 손목 (EiH, 몸통 기준점 REF).
# 사용: bash run_r1pro.sh [SCENE=0] [CAMS=head,left,right] [FRAMES=100] [SEED=0] [GPU=1] [REF=base_x_h0.20]
# 환경변수: KALIB_SIM_URL (장면 서버, 기본 http://127.0.0.1:8775), OUT (결과 상위 폴더, 기본 bench_r1pro/f${FRAMES}_seed${SEED}_dq0),
#           SEQ_ARGS (make_sequence_r1pro.py 추가 인자, 예 "--waypoints 11"), R1_URDF (컨테이너 안 경로, 기본 서버의 r1pro_d405)
# 10 장면 본 실행 (Panda 프로토콜에 맞춤, 301 프레임 = 10 구간 x 30): r1pro10.sh
set -euo pipefail
SCENE=${1:-0}; CAMS=${2:-head,left,right}; FRAMES=${3:-100}; SEED=${4:-0}; GPU=${5:-1}; REF=${6:-base_x_h0.20}
KALIB=$HOME/Workspace/RSS27/baselines/Kalib
RUN=${OUT:-/data0/haebeom/RSS27/kalib/bench_r1pro/f${FRAMES}_seed${SEED}_dq0}/s${SCENE}
source $HOME/Workspace/RSS27/UniHeC/outputs/s101/env.sh
CK=/data0/haebeom/RSS27/kalib/ckpts
ln -sfn $CK $KALIB/third_party/spatial_tracker/checkpoints
for f in ZoeD_M12_NK.pt dpt_beit_large_384.pt; do ln -sf $CK/zoe/$f $KALIB/third_party/spatial_tracker/models/monoD/zoeDepth/ckpts/$f; done
mkdir -p $RUN
D="docker run --rm --network host -u $(id -u):$(id -g) -e HOME=/tmp -e OMP_NUM_THREADS=8 -e KALIB_SIM_URL=${KALIB_SIM_URL:-http://127.0.0.1:8775} ${R1_URDF:+-e R1_URDF=$R1_URDF} -e TORCH_HOME=/data0/haebeom/RSS27/kalib/torch_home \
   -e CUPY_CACHE_DIR=/data0/haebeom/RSS27/kalib/cupy_cache -e PYTHONPATH=/kalib -v $KALIB:/kalib"
for c in ${CAMS//,/ }; do
  [ -e $RUN/$c ] && { echo "s$SCENE $c: $RUN/$c exists, skipped (results are not overwritten)" | tee -a $RUN/summary.txt; continue; }
  T0=$(date +%s)
  $D -w /kalib/unihec_adapter -v /data0/haebeom:/data0/haebeom -v $HOME/Workspace/RSS27/UniHeC/data:/unihec/data:ro \
     -v $HOME/Workspace/RSS27/UniHeC/assets:/unihec/assets:ro kalib:cu121 \
     python make_sequence_r1pro.py --scene $SCENE --cam $c --frames $FRAMES --seed $SEED --ref $REF ${SEQ_ARGS:-} --out $RUN 2>&1 | grep -v Warn | tee $RUN/render_$c.log || true
  if [ ! -f $RUN/$c/sequence_meta.json ]; then echo "s$SCENE $c: no sequence (generator failed) | sequence $(( $(date +%s) - T0 )) s" | tee -a $RUN/summary.txt; continue; fi
  T1=$(date +%s)
  for try in 1 2 3 4; do            # one Kalib at a time per GPU (two 720x720 x 300 SpaTracker runs do not fit next to the servers); CUDA OOM: again
    flock /tmp/kalib_r1pro_gpu$GPU.lock $D -w /kalib --gpus "\"device=$GPU\"" --shm-size 16g $MACHA_DOCKER_ARGS kalib:cu121 python unihec_adapter/run_kalib.py --run $RUN/$c > $RUN/$c/kalib.log 2>&1 || true
    grep -q "out of memory" $RUN/$c/kalib.log || break
    echo "s$SCENE $c: CUDA out of memory (try $try), again in 60 s" | tee -a $RUN/oom.txt
    cp $RUN/$c/kalib.log $RUN/$c/kalib_oom$try.log; rm -rf $RUN/$c/frames/Kalib; sleep 60
  done
  echo "s$SCENE $c $(grep RESULT $RUN/$c/kalib.log || echo "no result: $(tail -1 $RUN/$c/kalib.log | cut -c1-200)") | container $(( $(date +%s) - T1 )) s | sequence $(( T1 - T0 )) s | total $(( $(date +%s) - T0 )) s" | tee -a $RUN/summary.txt
done
