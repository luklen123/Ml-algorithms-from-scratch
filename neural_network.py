import numpy as np

from layer import Layer
from loss_function import LossFunction



class NeuralNetwork:
    def __init__(
        self, 
        num_of_hidden_layers: int, 
        num_of_neurons: int, 
        batch_size: int = 30, 
        lr: float = 0.01, 
        adam: bool = True,
        threshold: float = 0.5, 
        learning_type: int = 2,
        initialization_type: int = 4
    ):
        
        if num_of_hidden_layers < 1 or num_of_neurons < 1 or batch_size < 1:
            raise ValueError("Number must be bigger than 0")
                             
        self.num_of_hidden_layers = num_of_hidden_layers
        self.num_of_neurons = num_of_neurons
        self.batch_size = batch_size
        self.lr = lr
        self.adam = adam
        self.threshold = threshold
        self.learning_type = learning_type
        self.initialization_type = initialization_type
        
        self.layers = []
        self.loss_history = []

    
    def _forward(self, X: np.ndarray):
        y = X
        for layer in self.layers:
            y = layer.forward(y)
        return y    

    
    def _backward(self, L: np.ndarray):
        l = L
        for layer in reversed(self.layers):
            l = layer.backward(l) 

    
    def _format_training_data(self, X: np.ndarray, y: np.ndarray):
        match self.learning_type:
            case 1:
                return self._get_batches(X, y, 1)
            case 2:
                return self._get_batches(X, y, self.batch_size)
            case 3:
                return [(X, y)]
            case _:
                raise ValueError("Invalid value for type_of_learning")
                
            
    def _get_batches(self, X: np.ndarray, y: np.ndarray, batch_size: int):
        m = X.shape[0]
        indices = np.random.permutation(m)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        batches = []
        for i in range(0, m, batch_size):
            X_batch = X_shuffled[i : i + batch_size]
            y_batch = y_shuffled[i : i + batch_size]
            batches.append((X_batch, y_batch))

        return batches

    
    def _create_layers(self, number_of_features: int):
        self.layers = [Layer(in_features=number_of_features, out_features=self.num_of_neurons, lr=self.lr, initialization_type=self.initialization_type, adam=self.adam)]
        for _ in range(self.num_of_hidden_layers - 1):
            self.layers.append(Layer(in_features=self.num_of_neurons, out_features=self.num_of_neurons, lr=self.lr, initialization_type=self.initialization_type, adam=self.adam))
        
        self.layers.append(Layer(in_features=self.num_of_neurons, out_features=1, lr=self.lr, activation_function_name="sigmoid", initialization_type=self.initialization_type, adam=self.adam))        


    def fit(self, X: np.ndarray, y: np.ndarray, max_iter: int, loss_function: LossFunction):
            m, n = X.shape
            self._create_layers(n)
    
            for i in range(max_iter):   
                training_data = self._format_training_data(X, y)
                epoch_loss = 0.0
                
                for X_batch, y_batch in training_data:
                    probabilities = self._forward(X_batch)
                    
                    L = loss_function.forward(probabilities, y_batch)
                    epoch_loss += L
                    
                    delta_L = loss_function.backward(probabilities, y_batch)
                    self._backward(delta_L)
                
                self.loss_history.append(epoch_loss / len(training_data))

    
    def predict(self, X: np.ndarray):
        probabilities = self._forward(X)
        y_pred = (probabilities >= self.threshold).astype(int)
        return y_pred