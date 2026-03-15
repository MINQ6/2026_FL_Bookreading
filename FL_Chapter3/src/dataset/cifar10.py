# cifar10 dataset

import torch
import torchvision
import numpy as np
import pickle

class CIFAR10_Dataset:
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger

    def _load_data(self) : 
        return torchvision.datasets.CIFAR10(
            root=self.config.data_dir,
            train=True,
            download=True,
        )
    
    def _split_data(self, dirichlet_alpha: float, num_clients: int, labels: np.ndarray):
        """
        Dirichlet 분포 기반 non-IID split (클래스별로 Dirichlet 비율 샘플링 후 client에 분배)
        -> 추후, CIFAR100 등의 추가 dataset class를 정의하면, 따로 빼서 재활용하는게 좋음
        return:
            client_indices: {client_id(int): np.array(indices)}
        """
        rng = np.random.default_rng(self.config.seed) # seed를 고정한 난수 생성기

        num_classes = int(labels.max() + 1)
        client_indices = {cid: [] for cid in range(1, num_clients + 1   )}  # client_id는 1부터 시작. 각 클라이언트가 가져갈 데이터의 인덱스를 담을 빈 리스트

        # 클래스별로 쪼개서 client에 분배 (Dirichlet)
        for c in range(num_classes):
            class_idx = np.where(labels == c)[0]
            rng.shuffle(class_idx)

            # 각 client가 클래스 c를 얼마나 가져갈지 비율 샘플링
            proportions = rng.dirichlet(alpha=np.full(num_clients, dirichlet_alpha))

            # 비율을 실제 데이터 개수로 변환해서 데이터를 자를 기준점으로 만듦
            split_points = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]
            class_splits = np.split(class_idx, split_points)

            for cid, idxs in enumerate(class_splits):
                client_indices[cid + 1].extend(idxs.tolist())

        # client별 인덱스를 np.array로 변환 + 셔플
        final_client_indices = {}
        for cid in range(1, num_clients + 1):
            idxs = np.array(client_indices[cid], dtype=np.int64)
            rng.shuffle(idxs)
            final_client_indices[cid] = idxs

        return final_client_indices

    def _check_dataset(self, labels) : # 어떤 클래스의 데이터를 몇 개씩 가졌는지 계산하고 화면에 출력해주는 메서드
        client_indicies = pickle.load(open(self.config.client_data_path, 'rb'))
        num_clients = self.config.num_clients
        for cid in range(1, num_clients + 1) :            
            client_data = labels[client_indicies[cid]]
            unique, counts = np.unique(client_data, return_counts=True)
            class_distribution = dict(zip(unique.tolist(), counts.tolist()))
            self.logger.info(f"Client {cid} has {len(client_data)} samples with class distribution: {class_distribution}")
        
    def setup_dataset(self) : 
        """
        총 num_clients개의 client_indices 생성해서 pkl 파일로 저장해두기
        예외 처리 : 이미 분할 파일이 존재하는 경우 덮어쓰지 않도록 처리
        """
        dataset = self._load_data()
        labels = np.array(dataset.targets)
        if not self.config.client_data_path.exists():            
            num_clients = self.config.num_clients
            dirichlet_alpha = self.config.dirichlet_alpha
            client_indices = self._split_data(dirichlet_alpha, num_clients, labels)
            with open(self.config.client_data_path, 'wb') as f:
                pickle.dump(client_indices, f)
            self.logger.info(f"Client data split file created at {self.config.client_data_path}.")
        else:
            self.logger.info(f"Client data split file already exists at {self.config.client_data_path}. Skipping split.")
        
        # 데이터셋 확인
        self._check_dataset(labels)

    # -- 데이터셋을 요청하면 반환하도록 구성 --
    
    def get_dataset(self, client_id, transform) : 
        if client_id == 0 : # server
            dataset = torchvision.datasets.CIFAR10(
                root=self.config.data_dir,
                train=False,
                download=True,
                transform=transform
            )
            return dataset
        elif client_id >= 1 and client_id <= self.config.num_clients : # clients
            dataset = torchvision.datasets.CIFAR10(
                root=self.config.data_dir,
                train=True,
                download=True,
                transform=transform
            )
            client_indices = pickle.load(open(self.config.client_data_path, 'rb'))
            client_data = torch.utils.data.Subset(dataset, client_indices[client_id]) # client_id 1부터 시작
            return client_data
        else :
            self.logger.error(f"Client ID {client_id} is out of range.")
            raise ValueError(f"Client ID {client_id} is invalid.")