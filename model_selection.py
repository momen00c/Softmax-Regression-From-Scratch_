import numpy as np

def train_vaild_test_split(X,y,valid_raito,test_raito,shuffle =True,random_state=42):
    np.random.seed(random_state)
    m = X.shape[0]
    if shuffle:
        shuffled_indictes = np.random.permutation(m)
    else:
        shuffled_indictes = np.arange(m)
    valid_size = int(m*valid_raito)
    test_size = int(m*test_raito)
    test_indicts = shuffled_indictes[:test_size]
    valid_indicts = shuffled_indictes[test_size:test_size+valid_size]
    train_indicts = shuffled_indictes[valid_size+test_size:]
    X_train = X[train_indicts]
    X_valid = X[valid_indicts]
    X_test  = X[test_indicts]
    y_train = y[train_indicts]
    y_valid = y[valid_indicts]
    y_test =  y[test_indicts]
    return X_train,X_valid,X_test,y_train,y_valid,y_test