# 외부에서 인자로 받는 경우, `변수명=$인자_순서`의 형태로 받아주면 됨.
# e.g. run_fl.sh 100 42 -> 100은 num_global_rounds, 42는 seed로 받음

num_global_rounds=$1
seed=$2
device=$3  # optional

python setup_fl.py --seed ${seed} --num_global_rounds ${num_global_rounds} --device ${device}

for current_round in $(seq 1 $num_global_rounds); do
    echo "Running round ${current_round} with seed=${seed}"
    for client_id in $(seq 1 10); do
        python run_client.py --seed ${seed} --num_global_rounds ${num_global_rounds} --current_round ${current_round} --client_id ${client_id} --device ${device} &
    done
    wait
    python run_server.py --seed ${seed} --num_global_rounds ${num_global_rounds} --current_round ${current_round} --device ${device}
    
done