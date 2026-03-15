## main.py for Federated Learning

# import necessary libraries
from pathlib import Path
from omegaconf import OmegaConf
import argparse
import torch
import os


# 구현한 모듈들 불러오기
from src.utils.utils import setup_seed, init_logger
from src.dataset.dataset import DatasetHelper
from src.model.model import ModelHelper
from src.core.core import FLHelper
from src.core.server import Server
from src.utils.cli import server_parse_args


def main(config) : 
    # 여기에 메인 로직을 구현. 최대한 간단히 작성하는 것이 목표.

    # 1. Set random seed and logger
    setup_seed(config.seed) # Reproducibility 위해 시드 설정
    logger = init_logger(config.server_log_path)
    
    # 2. Setup dataset 
    # 공개 데이터를 활용한 연합학습의 경우, 주어진 데이터를 랜덤하게 클라이언트들에게 분배하는 과정이 필요한데,
    # 이를 사전에 처리해두고 진행하는게, 추후 재현성이나 논문 작성, 실험 관리 측면에서 유용
    dataset_helper = DatasetHelper(config, logger)
    dataset_helper.setup_dataset()
    model_helper = ModelHelper(config, logger) 
    device=config.device
    
    # 3. Setup server and clients
    server = Server(config, logger, dataset_helper, model_helper, device)
    new_global_model_weight = server.aggregate_models(config.current_round)
    torch.save(new_global_model_weight, config.model_dir / f"global_model_weight_round_{config.current_round + 1:03d}.pth")
    logger.info(f"--- Global Round {config.current_round} completed ---")
    
    if config.current_round % config.eval_interval == 0 :
        server.evaluate_model(new_global_model_weight)
          
    if config.remove_source : 
        server.remove_source_client_models(config.current_round)  
    return


if __name__ == "__main__":
    args = server_parse_args()
    config_path = Path(args.config)
    config = OmegaConf.load(config_path)
    
    # **주의 : 이 과정에서, argparse로 받은 인자들로 config를 덮어씌움.
    ## 예 : config에 seed가 123으로 되어있어도, args.seed (여기서는 42)로 덮어씌워짐.
    config.seed = args.seed
    config.training.num_global_rounds = args.num_global_rounds
    config.current_round = args.current_round
    config.remove_source = args.remove_source
    
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    config.device = f"cuda:0"


    # config에서 _dir로 끝나는 경로들은 Path 객체로 변환 및 디렉토리 생성, _path는 Path로만 변경
    for key, value in config.items():
        if key.endswith("_dir"):
            config[key] = Path(value)
            config[key].mkdir(parents=True, exist_ok=True)
        elif key.endswith("_path"):
            config[key] = Path(value)

    
    main(config)