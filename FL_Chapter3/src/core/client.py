import torch
import torchvision
from copy import deepcopy
from collections import OrderedDict


class Client : 
    def __init__(self, config : dict, logger, dataset_helper, model_helper, client_id, device) :
        self.config = config
        self.logger = logger
        self.dataset_helper = dataset_helper
        self.model_helper = model_helper
        self.client_id = client_id
        self.device = device
        self._setup_dataloader()
        self._setup_model()
        self._setup_loss_fn()
        self._setup_optimizer()
    
    def _setup_dataloader(self) : 
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        dataset = self.dataset_helper.get_dataset(client_id=self.client_id, transform=transform)
        self.dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
        )
        self.datasize = len(dataset)
        print(f"Client {self.client_id} - Data size: {self.datasize}")

    def _setup_model(self) :
        self.local_model = self.model_helper.get_model()
        
    def _setup_loss_fn(self) : 
        if self.config.training.loss_fn == 'cross_entropy' :
            self.loss_fn = torch.nn.CrossEntropyLoss()
        else :
            raise NotImplementedError(f"Loss function {self.config.training.loss_fn} not implemented.")
    
    def _setup_optimizer(self):
        opt_name = self.config.training.optimizer.lower()
        
        if opt_name == 'sgd':
            self.optimizer = torch.optim.SGD(
                self.local_model.parameters(),
                lr=self.config.training.learning_rate,
                momentum=self.config.training.momentum,
                weight_decay=self.config.training.weight_decay
            )
        elif opt_name == 'adam':
            # Adam은 momentum 파라미터를 사용하지 않음 (내부적으로 beta1, beta2로 관리)
            self.optimizer = torch.optim.Adam(
                self.local_model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay
            )
        else:
            raise NotImplementedError(f"Optimizer {opt_name} not implemented.")
    
    # -- 서버로부터 전달받은 글로벌 모델 가중치로 로컬 모델 초기화 --
    def update_model(self, global_model_weight : OrderedDict):
        self.local_model.load_state_dict(global_model_weight)
        self._setup_optimizer()
        
    def train(self) :
        self.local_model.train()
        self.local_model.to(self.device)
        for epoch in range(self.config.training.local_epochs) :
            for batch_idx, (images, labels) in enumerate(self.dataloader) :

                if images.size(0) == 1:
                    continue
                images, labels = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                output = self.local_model(images)
                loss = self.loss_fn(output, labels)
                loss.backward()
                self.optimizer.step()
    
    def get_model_info(self) -> OrderedDict :
        return {
                'model_weight' : deepcopy(self.local_model.state_dict()),
                'data_size' : self.datasize
            }