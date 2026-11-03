import numpy as np
from scipy.special import expit
from metrics import precision_score, recall_score, f1_score



class LogisticRegression:
    def __init__(self, max_iter: int = 1000, learning_rate: float = 0.001, threshold: float = 0.5, initialize_type: int = 0, tol: float = None):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.threshold = threshold
        self.initialize_type = initialize_type
        self.tol = tol

    
    def initialize_parameters(self, d: int):
        match self.initialize_type:
            case 1:
                self.w = np.zeros(d) 
            case 2:
                self.w = np.ones(d) * 5.0
            case 3:
                self.w = np.random.uniform(-1, 1, d) 
            case 4:
                self.w = np.random.normal(0, 0.01, d)
            case 5:
                self.w = np.random.rand(d)
            case _:
                self.w = np.zeros(d)

    
    def sigmoid(self, z: np.ndarray):
        return expit(z)

    
    def loss_function(self, y_pred: np.ndarray, y: np.ndarray):
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        
        return -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
                
            
    def fit(self, X: np.ndarray, y: np.ndarray):
        self.loss_history = []
        self.f1_history = []
        self.precision_history = []
        self.recall_history = []
        
        N, d = X.shape
        X = np.c_[X, np.ones((N, 1))]
        self.initialize_parameters(d + 1) 

        for i in range(self.max_iter):
            
            # Calculate values
            z = X @ self.w
            probabilities = self.sigmoid(z)

            # Calculate loss function
            L = self.loss_function(probabilities, y)
            self.loss_history.append(L)

            # Calculate F1, Precision, Recall
            y_pred = (probabilities >= self.threshold).astype(int)
            self.f1_history.append(f1_score(y_pred, y))
            self.precision_history.append(precision_score(y_pred, y))
            self.recall_history.append(recall_score(y_pred, y))

            if self.tol is not None and i > 0 and abs(self.loss_history[-2] - L) < self.tol:
                break
            
            # Calculate gradient
            delta_L = - (y - probabilities) @ X / N
            
            # Update weights
            self.w -= self.learning_rate * delta_L
            
        return self.loss_history


    def predict(self, X: np.ndarray):
        N, d = X.shape
        X = np.c_[X, np.ones((N, 1))]
        probabilities = self.sigmoid(X @ self.w)
        y_pred = (probabilities >= self.threshold).astype(int)

        return y_pred
        