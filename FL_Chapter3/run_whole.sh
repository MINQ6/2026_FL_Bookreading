#!/bin/bash
## Bash 파일로 실행 시키기 위한 스크립트

# Seed를 2026, 2027, 2028로 바꿔가며 3번 실행

for seed in 2026 2027 2028; do
  for lr in 0.1 0.01 0.001; do
    
    echo "Running with seed=${seed}, lr=${lr}"
    
    python main.py \
      --seed ${seed} \
      training.learning_rate=${lr} \
      experiment_name=cifar10/Dirichlet_100.0/fedavg/resnet18/10_Clients/seed_${seed}/lr_${lr}/ &
    
  done
done

## fire

# for seed in 2026 2027 2028; do
#   for lr in 0.1 0.01 0.001; do
    
#     echo "Running with seed=${seed}, lr=${lr}"
    
#     python main.py \
#       --seed ${seed} \
#       --training.learning_rate ${lr} \
#       --experiment_name cifar10/Dirichlet_100.0/fedavg/resnet18/10_Clients/seed_${seed}/lr_${lr}/ &
    
#   done
# done

### fire가 편하긴 하지만, argparse에 비해 정교한 argument 제어가 어려움. (choices, required 등)