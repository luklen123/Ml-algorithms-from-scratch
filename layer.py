import numpy as np
from scipy.special import expit



class Layer:
    def __init__(
        self,
        in_features: int,
        out_features: int,
        lr: float = 0.01, 
        initialization_type: int = 4, 
        activation_function_name: str = "relu", 
        adam: bool = True
    ):
        
        if in_features < 1 or out_features < 1:
            raise ValueError("Invalid number/numbers passed in Layer constructor")
        
        self.in_features = in_features
        self.out_features = out_features
        self.lr = lr
        self.initialization_type = initialization_type
        self.activation_function_name = activation_function_name
        self.adam = adam

        self.iteration = 1
        self.W, self.b = self.initialize_weights_and_bias()
        self.W_cache_m = np.zeros((self.in_features, self.out_features))
        self.W_cache_v = np.zeros((self.in_features, self.out_features))
        self.b_cache_m = np.zeros(self.out_features)
        self.b_cache_v = np.zeros(self.out_features)

    
    def initialize_weights_and_bias(self):
        match self.initialization_type:
            case 1:
                return np.zeros((self.in_features, self.out_features)), np.zeros(self.out_features)
            case 4:
                return np.random.normal(0, 0.01, size=(self.in_features, self.out_features)), np.random.normal(0, 0.01, self.out_features)
            case 6: 
                return np.random.normal(0, 1.0, size=(self.in_features, self.out_features)), np.zeros(self.out_features)
            case 7: 
                return np.random.normal(0, np.sqrt(2.0 / self.in_features), size=(self.in_features, self.out_features)), np.zeros(self.out_features)
            case 8: 
                return np.random.normal(0, 10.0, size=(self.in_features, self.out_features)), np.zeros(self.out_features)
            case _:
                raise ValueError("Invalid value in initialization_type")
                    

    def activation_function(self, z: np.ndarray):
        match self.activation_function_name:
            case "relu":
                return np.maximum(0, z)
            case "sigmoid":
                return expit(z)

    
    def forward(self, X: np.ndarray):
        m, n = X.shape 
        if n != self.in_features:
            raise ValueError("Invalid matrice passed to forward function")
        
        z = X @ self.W + self.b
        y = self.activation_function(z)

        self.X_cache = X
        self.z_cache = z
        
        return y

    
    def backward(self, delta_L: np.ndarray):
        N, _ = delta_L.shape
        
        match self.activation_function_name:
            case "relu":
                delta_Z = delta_L * np.where(self.z_cache > 0, 1, 0)
            case "sigmoid":
                A = expit(self.z_cache)
                delta_Z = delta_L * (A * (1 - A))

        delta_X = delta_Z @ self.W.T

        delta_W = self.X_cache.T @ delta_Z / N
        delta_b = np.sum(delta_Z, axis=0) / N
        
        if self.adam:
            beta1 = 0.9
            beta2 = 0.99
            elipson = 1e-9

            # FOR Weights 
            m = self.W_cache_m * beta1 + (1 - beta1) * delta_W
            self.W_cache_m = m
            m_hat = m / (1 - beta1 ** self.iteration)

            v = self.W_cache_v * beta2 + (1 - beta2) * (delta_W ** 2)
            self.W_cache_v = v
            v_hat = v / (1 - beta2 ** self.iteration)

            self.W -= self.lr * m_hat / (np.sqrt(v_hat) + elipson)
  
            # FOR Bias
            m = self.b_cache_m * beta1 + (1 - beta1) * delta_b
            self.b_cache_m = m
            m_hat = m / (1 - beta1 ** self.iteration) 
            
            v = self.b_cache_v * beta2 + (1 - beta2) * (delta_b ** 2)
            self.b_cache_v = v
            v_hat = v / (1 - beta2 ** self.iteration)
            
            self.b -= self.lr * m_hat / (np.sqrt(v_hat) + elipson)
        else :          
            self.W -= self.lr * delta_W
            self.b -= self.lr * delta_b
        
        self.iteration += 1

        return delta_X