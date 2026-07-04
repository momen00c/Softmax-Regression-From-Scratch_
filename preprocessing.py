import numpy as np



class add_bias:
    def fit(self,X,y=None): 
        return self 
    def transform(self,X,y=None):
        return np.c_[np.ones((X.shape[0],1)),X] 
    def fit_transform(self,X,y=None): 
        self.fit(X) 
        return self.transform(X,y=None)



class Standardize:
    def __init__(self):
        self.mean = None
        self.std = None
    def fit(self,X,y=None):
        self.mean=X.mean(axis=0)
        self.std =X.std(axis=0)
        
    def transform(self,X,y=None):
        if self.mean is None or self.std is None:
            raise ValueError("The scaler has not been fitted yet.")
        X = X.copy()
        X_new = (X-self.mean)/(self.std+1e-8)
        return X_new
    def fit_transform(self,X,y=None):
        self.fit(X)
        return self.transform(X)
    
class OneHotEncode:
    def __init__(self):
        self.calss = None
        self.mapping = {}
    def fit(self,X,y=None):
        
        self.calss = np.unique(X)
        for i,value in enumerate(self.calss ):
            self.mapping[value] =i
        return self   
    def transform(self,X,y=None):

        if self.calss is None:
            raise ValueError("there no calss you should fit first")
            
        y_new = X.copy()
        for i in range(len(X)):
            y_new[i] = self.mapping[X[i]]
            
        zero_arr= np.zeros((len(y_new),len(self.calss)),dtype=int)
        
        for i in range(zero_arr.shape[0]):
            zero_arr[i,y_new[i]]=1
            
        return zero_arr
    def fit_transform(self,X,y=None):
        self.fit(X)
        return self.transform(X)
    
