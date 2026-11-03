import numpy as np 



def precision_score(y_pred, y):
    if y_pred.shape[0] != y.shape[0]:
        raise ValueError("Shapes have to be the same.")

    TP = 0
    FP = 0
    N = y.shape[0]
    for i in range(N):
        if y_pred[i] == 1:
            if y[i] == 1:
                TP += 1
            else:
                FP += 1
                
    if (TP + FP) == 0:
        return 0.0
        
    return TP / (TP + FP)


def recall_score(y_pred, y):
    if y_pred.shape[0] != y.shape[0]:
        raise ValueError("Shapes have to be the same.")

    TP = 0
    FN = 0
    N = y.shape[0]
    for i in range(N):
        if y[i] == 1:
            if y_pred[i] == 1:
                TP += 1
            else:
                FN += 1
                
    if (TP + FN) == 0:
        return 0.0
        
    return TP / (TP + FN)


def f1_score(y_pred, y):
    if y_pred.shape[0] != y.shape[0]:
        raise ValueError("Shapes have to be the same.")

    precision = precision_score(y_pred, y)
    recall = recall_score(y_pred, y)

    if (precision + recall) == 0:
        return 0.0
        
    return 2 * precision * recall / (precision + recall)


def accuracy_score(y_pred, y):
    if y_pred.shape[0] != y.shape[0]:
        raise ValueError("Shapes have to be the same.")
        
    y_pred = np.asarray(y_pred)
    y = np.asarray(y)
    
    return np.mean(y_pred == y)