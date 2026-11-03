import numpy as np
import random 



def k_fold_split(k, X_train, y_train):
    N = X_train.shape[0]
    
    if N // k < 30:
        raise ValueError("Fold size is too small")
        
    indexes = list(range(N))
    random.shuffle(indexes)

    X_folds = [[] for _ in range(k)]
    y_folds = [[] for _ in range(k)]
    
    X_arr = np.asarray(X_train)
    y_arr = np.asarray(y_train)
    
    for i in range(N):
        fold_idx = i % k  
        X_folds[fold_idx].append(X_arr[indexes[i]])
        y_folds[fold_idx].append(y_arr[indexes[i]])
        
    X_folds = [np.array(fold) for fold in X_folds]
    y_folds = [np.array(fold) for fold in y_folds]
        
    return X_folds, y_folds