import torch
import torchvision
from copy import deepcopy
from collections import OrderedDict
from pathlib import Path
import pickle

class Server : 
    def __init__(self, config : dict, logger, dataset_helper, model_helper, device) :
        self.config = config
        self.logger = logger
        self.dataset_helper = dataset_helper
        self.model_helper = model_helper
        self.device = device
        
    
    """
    Aggregation Method 구현
    1. FedAvg
    2. 기타 기법들 (추후 확장 가능)
    3. 예외 처리
    4. 확장성 고려 : -> Aggregate_models도 추후에는 별도의 파일로 분리 가능
    """
    def _load_client_weight(self, client_id, current_round, data_size) : 
        return {
            'model_weight' : torch.load(self.config.model_dir / f"client_{client_id:03d}_model_weight_round_{current_round:03d}.pth"),
            'data_size' : data_size
        }
    
    def _get_client_info(self, current_round) : 
        client_selection = pickle.load(open(self.config.client_selection_path, "rb"))
        current_clients = client_selection[current_round]
        return current_clients
    
    def aggregate_models(self, current_round : int):
        """
        **확장성 고민 및 예외 처리**
        확장성 : FedAvg 외의 aggregation 기법도 쉽게 추가 가능하도록 구조 설계
        예외 처리 : 구현되지 않은 aggregation 기법에 대해 명확한 에러 메시지 제공
        """
        target_clients = self._get_client_info(current_round)
        datasizes = self.dataset_helper.get_datasizes() # {1 : 5000, 2 : 6000, ...}
        datasizes = {client_id : datasizes[client_id] for client_id in target_clients} # 현재 라운드에 선택된 클라이언트들의 데이터 사이즈만 필터링
        total_data_size = sum(datasizes.values())
        model_info = {client_id : self._load_client_weight(client_id, current_round, data_size)
                      for client_id, data_size in datasizes.items()}       
        new_global_model_weight = deepcopy(model_info[1]['model_weight']) # key는 client_id 중 하나로 초기화
        
        if self.config.aggregation_func_name.lower() in ['fedavg', 'fed_avg'] :
            new_global_model_weight = self._fedavg(new_global_model_weight, total_data_size, model_info)
        else :
            raise NotImplementedError(f"Aggregation method {self.config.aggregation_func_name} not implemented.") # 예외 처리에 익숙해지
        self.logger.info(f"Aggregated global model using {self.config.aggregation_func_name} from clients: {list(model_info.keys())}")
        return new_global_model_weight
    
    def _fedavg(self, new_global_model_weight : OrderedDict, total_data_size : int, model_info : dict   ):
        """
        FedAvg 알고리즘 구현
        """
        for key in new_global_model_weight.keys():
            new_global_model_weight[key] = sum([client_weights['model_weight'][key] * (client_weights['data_size'] / total_data_size)
                                                for client_weights in model_info.values()])
        return new_global_model_weight
        
    """
    Evaluation Method 구현
    1. 모델 평가 로직
    2. 예외 처리
    3. 확장성 고려 : -> Evaluate_model도 추후에는 별도의 파일로 분리 가능
    """
    
    
    def _setup_dataloader(self) : 
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        test_dataset = self.dataset_helper.get_dataset(client_id=0, transform=transform) # server용 데이터셋
        self.test_dataloader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=self.config.training.test_batch_size,
            shuffle=False,
            num_workers=self.config.num_workers
        )

    def _setup_model(self) :
        self.global_model = self.model_helper.get_model()
    
    
    
    def evaluate_model(self, model_weight):
        self._setup_dataloader()
        self._setup_model()

        self.global_model.load_state_dict(model_weight) 
        self.global_model.eval()
        self.global_model.to(self.device)
        total, correct = 0, 0
        with torch.no_grad():
            for batch in self.test_dataloader:
                predicted, labels = self._step(batch)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        accuracy = 100 * correct / total
        self.logger.info(f'Global Model Accuracy on Test Dataset: {accuracy:.2f}%')
        return accuracy

    def _step(self, batch) : 
        images, labels = batch
        images, labels = images.to(self.device), labels.to(self.device)
        outputs = self.global_model(images)
        _, predicted = torch.max(outputs.data, 1)
        return predicted, labels
    
    def get_model_weight(self) :
        return self.global_model.state_dict()
    
    def remove_source_client_models(self, current_round : int) :
        weight_paths = self.config.model_dir.glob(f"*_{current_round:03d}.pth")
        [path.unlink() for path in weight_paths if "global_model_weight" not in path.name]