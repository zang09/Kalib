# Kalib(SpaTracker + PnP) 실행용 얇은 이미지: macha-activecalib:cu121(torch 2.1.2 cu121, open3d, nvdiffrast, trimesh) 위에
# Kalib/SpaTracker 가 더 필요로 하는 패키지만 추가. 원본 Dockerfile(pytorch 1.13 cu116 devel, pyrfuniverse, gdown 빌드 내 다운로드,
# 없는 dataset 폴더 COPY)은 루트 디스크·빌드 실패 문제로 쓰지 않음. 체크포인트는 /data0 에서 마운트.
FROM macha-activecalib:cu121
RUN pip install --no-cache-dir timm==0.6.7 einops easydict termcolor pyrr gdown pybullet mediapy ipdb cupy-cuda12x flow-vis
ENV MPLBACKEND=Agg
