import torch
import torchvision
from copy import deepcopy
from collections import OrderedDict


class Server : 
    def __init__(self, config : dict, logger, dataset_helper, model_helper, device) :
        self.config = config
        self.logger = logger
        self.dataset_helper = dataset_helper
        self.model_helper = model_helper
        self.device = device
        
        self._setup_dataloader()
        self._setup_model()
    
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
    
    
    """
    Aggregation Method 구현
    1. FedAvg
    2. 기타 기법들 (추후 확장 가능)
    3. 예외 처리
    4. 확장성 고려 : -> Aggregate_models도 추후에는 별도의 파일로 분리 가능
    """
    def aggregate_models(self, model_info : dict):
        """
        **확장성 고민 및 예외 처리**
        확장성 : FedAvg 외의 aggregation 기법도 쉽게 추가 가능하도록 구조 설계
        예외 처리 : 구현되지 않은 aggregation 기법에 대해 명확한 에러 메시지 제공
        """
        new_global_model_weight = deepcopy(self.global_model.state_dict())
        total_data_size = sum([client_info['data_size'] for client_info in model_info.values()])
        
        if self.config.aggregation_func_name.lower() in ['fedavg', 'fed_avg'] :
            new_global_model_weight = self._fedavg(new_global_model_weight, total_data_size, model_info)
            self.global_model.load_state_dict(new_global_model_weight)
        else :
            raise NotImplementedError(f"Aggregation method {self.config.aggregation_func_name} not implemented.") # 예외 처리에 익숙해지
    
    def _fedavg(self, new_global_model_weight : OrderedDict, total_data_size : int, model_info : dict):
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
    def evaluate_model(self):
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