import torch
import pickle

class FLHelper : 
    def __init__(self, config, logger) : 
        self.config = config
        self.logger = logger
        self.client_num = config.num_clients
        self.client_selection_ratio = config.client_selection_ratio
        self.num_global_rounds = config.training.num_global_rounds
    
    def _select_clients(self) :
        """
        매 라운드마다 참여할 클라이언트 선택
        """
        num_selected_clients = max(1, int(self.client_num * self.client_selection_ratio))
        # 간단히 랜덤 선택
        selected_clients = torch.randperm(self.client_num)[:num_selected_clients] + 1  # 클라이언트 ID가 1부터 시작한다고 가정
        selected_clients = selected_clients.tolist()
        return selected_clients
    
    def select_clients(self) : 
        """
        매 라운드마다 참여할 클라이언트 선택
        """
        if self.config.client_selection_path.exists() :
            self.logger.info(f"Client selection file already exists at {self.config.client_selection_path}. Skipping selection.")
            return
    
        selected_clients_per_round = {}
        for round_idx in range(1, self.num_global_rounds + 1) :
            selected_clients_per_round[round_idx] = self._select_clients()
        
        with open(self.config.client_selection_path, 'wb') as f :
            pickle.dump(selected_clients_per_round, f)
    
    def check_client_selection(self, current_round, client_id) :
        """
        현재 라운드에 선택된 클라이언트 확인
        """
        with open(self.config.client_selection_path, 'rb') as f :
            selected_clients_per_round = pickle.load(f)
        
        selected_clients = selected_clients_per_round.get(current_round, [])
        if client_id in selected_clients :
            self.logger.info(f"Client {client_id} is selected for round {current_round}.")
            return True
        else :
            self.logger.info(f"Client {client_id} is NOT selected for round {current_round}.")
            return False