from copy import deepcopy
import torchvision


class ModelHelper : 
    def __init__(self, config : dict, logger) :
        self.config = config
        self.logger = logger
        self.model = None
        self._setup_model()
    
    def _setup_model(self) :
        if self.config.model_name == 'resnet18' :
            self.model = torchvision.models.resnet18(num_classes=10, pretrained=False)
        else :
            raise NotImplementedError(f"Model {self.config.model_name} not implemented.") # 예외 처리에 익숙해지기  
    
    def get_model(self) :
        return deepcopy(self.model)