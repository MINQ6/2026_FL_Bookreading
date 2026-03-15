

class DatasetHelper:
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.dataset = None

    def setup_dataset(self, check_dataset = False):
        """
        1. 확장성 : 다양한 데이터셋을 쉽게 추가할 수 있도록 설계
        2. 유연성 : 데이터셋의 전처리, 분할 방법 등을 설정 파일을 통해 조정 가능
        3. 재현성 : 동일한 설정으로 데이터셋을 로드할 수 있도록 보장
        4. 로깅 : 데이터셋 로딩 과정에서 발생하는 이슈나 상태를 로깅
        """
        
        dataset_name = self.config.dataset_name.lower()
        if dataset_name == 'cifar10':
            from src.dataset.cifar10 import CIFAR10_Dataset
            self.dataset = CIFAR10_Dataset(self.config, self.logger)
            if check_dataset :
                self.dataset.setup_dataset()
        else:
            self.logger.error(f"Dataset {dataset_name} is not supported.")
            raise NotImplementedError(f"Dataset {dataset_name} is not implemented.")
    
    def get_dataset(self, client_id, transform=None): 
        if self.dataset is None:
            self.logger.error("Dataset is not set up. Call setup_dataset() first.")
            raise ValueError("Dataset is not set up.")
        
        return self.dataset.get_dataset(client_id, transform)
    
    def get_datasizes(self) : 
        if self.dataset is None:
            self.logger.error("Dataset is not set up. Call setup_dataset() first.")
            raise ValueError("Dataset is not set up.")
        
        return self.dataset.get_datasizes()