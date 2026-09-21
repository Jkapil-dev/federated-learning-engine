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

class ToyTrainer(ClientTrainer):
    """A minimal Toy Trainer implementation that replicates the previous behavior."""
    def train(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        print("CLIENT TRAINING")
        updated = [p + np.random.rand(*p.shape) for p in parameters]
        return updated, 1, {}

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[float, int, Dict[str, Any]]:
        return 0.0, 1, {}
