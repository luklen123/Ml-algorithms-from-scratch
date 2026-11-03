import numpy as np
from abc import ABC, abstractmethod



class LossFunction(ABC):
    @abstractmethod
    def forward(self, A: np.ndarray, y: np.ndarray):
        pass
    
    @abstractmethod
    def backward(self, A: np.ndarray, y: np.ndarray):
        pass


class BinaryCrossEntropy(LossFunction):
    def forward(self, A: np.ndarray, y: np.ndarray):
        epsilon = 1e-15
        A = np.clip(A, epsilon, 1 - epsilon)
        return -np.mean(y * np.log(A) + (1 - y) * np.log(1 - A))
    
    def backward(self, A: np.ndarray, y: np.ndarray):
        epsilon = 1e-15
        A = np.clip(A, epsilon, 1 - epsilon)
        return (A - y) / (A * (1 - A)) 