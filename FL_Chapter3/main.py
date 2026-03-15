## main.py for Federated Learning

# import necessary libraries
import random
from pathlib import Path
from omegaconf import OmegaConf
import argparse

# 구현한 모듈들 불러오기
from src.utils.utils import setup_seed, init_logger
from src.dataset.dataset import DatasetHelper
from src.model.model import ModelHelper
from src.core.server import Server
from src.core.client import Client
import torch

def parse_args():
    parser = argparse.ArgumentParser(description="Federated Learning Main Script") # 터미널에서 들어오는 것들을 번역해주는 일종의 번역기
    parser.add_argument(
        "--config",
        type=str,
        default="configs/fedavg.yaml",
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    args, unknown = parser.parse_known_args() # parse_args()
    return args, unknown

def main(config) : 
    # 여기에 메인 로직을 구현. 최대한 간단히 작성하는 것이 목표.

    # 1. Set random seed and logger
    setup_seed(config.seed) # Reproducibility 위해 시드 설정
    logger = init_logger(config.log_path)
    
    # 2. Setup dataset 
    # 공개 데이터를 활용한 연합학습의 경우, 주어진 데이터를 랜덤하게 클라이언트들에게 분배하는 과정이 필요한데,
    # 이를 사전에 처리해두고 진행하는게, 추후 재현성이나 논문 작성, 실험 관리 측면에서 유용
    dataset_helper = DatasetHelper(config, logger)
    dataset_helper.setup_dataset()
    model_helper = ModelHelper(config, logger)
    device=config.device
    
    # 3. Setup server and clients
    server = Server(config, logger, dataset_helper, model_helper, device)
    clients = {}
    for client_id in range(1, config.num_clients + 1) :
        clients[client_id] = Client(config, logger, dataset_helper, model_helper, client_id, device)
    # 2. Main training loop
    for current_round in range(1, config.training.num_global_rounds + 1) :
        logger.info(f"--- Global Round {current_round} ---")
        
        global_model_weight = server.get_model_weight()
        
        # 교정: 이번 라운드에 참여할 클라이언트 무작위 샘플링 (비복원 추출)
        selected_client_ids = random.sample(
            list(clients.keys()), 
            config.training.clients_per_round
        )
        logger.info(f"Selected clients for this round: {selected_client_ids}")

        model_info = {}
        for client_id in selected_client_ids :
            client = clients[client_id]
            client.update_model(global_model_weight)
            client.train()
            model_info[client_id] = client.get_model_info()
        
        server.aggregate_models(model_info)
        
        if current_round % config.eval_interval == 0 :
            server.evaluate_model()
            
        save_path = config.model_dir / f"global_model_round_{current_round}.pth"
        torch.save(server.get_model_weight(), save_path)
        logger.info(f"Round {current_round} Global model saved at: {save_path}")
    
    return


if __name__ == "__main__":
    args, unknown = parse_args()
    config_path = Path(args.config)
    config = OmegaConf.load(config_path)
    config = OmegaConf.merge(config, OmegaConf.create(vars(args))) # 뒤에걸로 덮어씀
    cli_conf = OmegaConf.from_dotlist(unknown) # dot 표기 문자열을 계층적으로 변경해줌
    config = OmegaConf.merge(config, cli_conf)
    
    # config에서 _dir로 끝나는 경로들은 Path 객체로 변환 및 디렉토리 생성, _path는 Path로만 변경
    for key, value in config.items():
        if key.endswith("_dir"):
            config[key] = Path(value)
            config[key].mkdir(parents=True, exist_ok=True)
        elif key.endswith("_path"):
            config[key] = Path(value)

    
    main(config)
    
# # main.py (Fire version)

# import random
# from pathlib import Path
# import fire
# import torch
# from omegaconf import OmegaConf

# # 구현한 모듈들
# from src.utils.utils import setup_seed, init_logger
# from src.dataset.dataset import DatasetHelper
# from src.model.model import ModelHelper
# from src.core.server import Server
# from src.core.client import Client


# def convert_paths(cfg):
#     """
#     config 안에서 *_dir, *_path를 재귀적으로 Path로 변환
#     """
#     for key in cfg:
#         if isinstance(cfg[key], dict):
#             convert_paths(cfg[key])
#         elif key.endswith("_dir"):
#             cfg[key] = Path(cfg[key])
#             cfg[key].mkdir(parents=True, exist_ok=True)
#         elif key.endswith("_path"):
#             cfg[key] = Path(cfg[key])


# def main(
#     config: str = "configs/fedavg.yaml",
#     seed: int = 42,
#     **overrides, # 설정되지 않은 설정들이 들어오도록 함.
# ):
#     """
#     Fire entry point

#     예:
#     python main.py --seed=2026 training.learning_rate=0.01
#     """

#     # 1️⃣ Load config
#     config_path = Path(config)
#     cfg = OmegaConf.load(config_path)

#     # 2️⃣ argparse 역할: seed 덮어쓰기
#     cfg.seed = seed

#     # 3️⃣ Fire가 넘긴 나머지 key=value 들 병합
#     if overrides:
#         cli_conf = OmegaConf.create(overrides)
#         cfg = OmegaConf.merge(cfg, cli_conf)

#     # 4️⃣ Path 처리
#     convert_paths(cfg)

#     # ============================
#     # ===== 기존 main 로직 =======
#     # ============================

#     setup_seed(cfg.seed)
#     logger = init_logger(cfg.log_path)

#     dataset_helper = DatasetHelper(cfg, logger)
#     dataset_helper.setup_dataset()

#     model_helper = ModelHelper(cfg, logger)
#     device = cfg.device

#     server = Server(cfg, logger, dataset_helper, model_helper, device)

#     clients = {
#         cid: Client(cfg, logger, dataset_helper, model_helper, cid, device)
#         for cid in range(1, cfg.num_clients + 1)
#     }

#     for current_round in range(1, cfg.training.num_global_rounds + 1):
#         logger.info(f"--- Global Round {current_round} ---")

#         global_model_weight = server.get_model_weight()

#         selected_client_ids = random.sample(
#             list(clients.keys()),
#             cfg.training.clients_per_round
#         )
#         logger.info(f"Selected clients: {selected_client_ids}")

#         model_info = {}
#         for cid in selected_client_ids:
#             client = clients[cid]
#             client.update_model(global_model_weight)
#             client.train()
#             model_info[cid] = client.get_model_info()

#         server.aggregate_models(model_info)

#         if current_round % cfg.eval_interval == 0:
#             server.evaluate_model()

#         save_path = cfg.model_dir / f"global_model_round_{current_round}.pth"
#         torch.save(server.get_model_weight(), save_path)
#         logger.info(f"Saved model at: {save_path}")


# if __name__ == "__main__":
#     fire.Fire(main)