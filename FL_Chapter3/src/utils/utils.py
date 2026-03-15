from pathlib import Path
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn

import logging

def setup_seed(seed):
    torch.manual_seed(seed) # torch 난수 고정(dropout.. 등등)
    torch.cuda.manual_seed_all(seed) # 현재 GPU 난수 고정
    torch.cuda.manual_seed(seed) # 모든 멀티 GPU 난수 고정
    np.random.seed(seed) # numpy 난수 고정
    random.seed(seed) # 기본 random 난수 고정
    cudnn.deterministic = True # 같은 입력은 항상 같은 결과 보장. 다만 속도가 느려질 수 있고, 일부 연산은 안될 수 있음
    
def init_logger(log_path):
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s %(message)s',
                        datefmt='%Y%m%d-%H:%M:%S',
                        filename=log_path,
                        filemode='w')
    console = logging.StreamHandler()
    console.setLevel(logging.INFO) # 터미널에는 중요한 정보만 출력하도록
    logging.getLogger('').addHandler(console)
    return logging


