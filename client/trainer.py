import abc
from typing import List, Tuple, Dict, Any
import numpy as np

class ClientTrainer(abc.ABC):
    @abc.abstractmethod
    def train(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """
        Train the model locally.
        
        Args:
            parameters: The current global parameters
            config: Configuration dictionary from the server
            
        Returns:
            updated_parameters, num_examples, metrics
        """
        pass

    @abc.abstractmethod
    def evaluate(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[float, int, Dict[str, Any]]:
        """
        Evaluate the model locally.
        
        Args:
            parameters: The current global parameters
            config: Configuration dictionary from the server
            
        Returns:
            loss, num_examples, metrics
        """
        pass

class TinyTextTrainer(ClientTrainer):
    """A tiny text model trainer for demonstrating federated learning."""
    def __init__(self, dataset):
        from model.simple_model import TinyTextModel, WORD_TO_IDX
        import torch
        import torch.nn as nn
        self.model = TinyTextModel()
        self.dataset = dataset
        self.criterion = nn.CrossEntropyLoss()
        
        # Convert dataset to tensors
        self.x_data = torch.tensor([WORD_TO_IDX[inp] for inp, tgt in self.dataset], dtype=torch.long)
        self.y_data = torch.tensor([WORD_TO_IDX[tgt] for inp, tgt in self.dataset], dtype=torch.long)

    def _set_parameters(self, parameters):
        import torch
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def _get_parameters(self):
        return [val.detach().cpu().numpy() for _, val in self.model.state_dict().items()]

    def train(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        import torch
        self._set_parameters(parameters)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.5)

        self.model.train()
        for _ in range(10): # Train for 10 epochs
            optimizer.zero_grad()
            outputs = self.model(self.x_data)
            loss = self.criterion(outputs, self.y_data)
            loss.backward()
            optimizer.step()

        metrics = {"loss": float(loss.item())}
        return self._get_parameters(), len(self.dataset), metrics

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[float, int, Dict[str, Any]]:
        import torch
        self._set_parameters(parameters)
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(self.x_data)
            loss = self.criterion(outputs, self.y_data)
        metrics = {"accuracy": float((outputs.argmax(dim=-1) == self.y_data).float().mean())}
        return float(loss.item()), len(self.dataset), metrics
