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
from src.core.core import FLHelper
from src.model.model import ModelHelper
from src.utils.cli import setup_parse_args

def main(config) : 
    # 여기에 메인 로직을 구현. 최대한 간단히 작성하는 것이 목표.

    # 1. Set random seed and logger
    setup_seed(config.seed) # Reproducibility 위해 시드 설정
    logger = init_logger(config.exp_log_path)
    
    fl_helper = FLHelper(config, logger)
    fl_helper.select_clients()
    
    # 2. Setup dataset 
    # 공개 데이터를 활용한 연합학습의 경우, 주어진 데이터를 랜덤하게 클라이언트들에게 분배하는 과정이 필요한데,
    # 이를 사전에 처리해두고 진행하는게, 추후 재현성이나 논문 작성, 실험 관리 측면에서 유용
    dataset_helper = DatasetHelper(config, logger)
    dataset_helper.setup_dataset(check_dataset=True)
    
    # 3. Setup model
    model_helper = ModelHelper(config, logger)
    model = model_helper.get_model()
    initial_model_path = config.model_dir / f"global_model_weight_round_001.pth"
    torch.save(model.state_dict(), initial_model_path)
    

if __name__ == "__main__":
    args = setup_parse_args()
    config_path = Path(args.config)
    config = OmegaConf.load(config_path)
    
    config.seed = args.seed
    config.training.num_global_rounds = args.num_global_rounds
    config.device_id = args.device

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    # config.device = f"cuda"
    
    # config에서 _dir로 끝나는 경로들은 Path 객체로 변환 및 디렉토리 생성, _path는 Path로만 변경
    for key, value in config.items():
        if key.endswith("_dir"):
            config[key] = Path(value)
            config[key].mkdir(parents=True, exist_ok=True)
        elif key.endswith("_path"):
            config[key] = Path(value)

    
    main(config)