#!/bin/bash
## Bash 파일로 실행 시키기 위한 스크립트

# 가상환경 실행
source ../fl_venv/bin/activate

# Seed를 2026, 2027, 2028로 바꿔가며 3번 실행

for seed in 2026 2027 2028; do
    echo "Running main.py with seed=${seed}"
    bash run_fl.sh 100 ${seed} 1
done