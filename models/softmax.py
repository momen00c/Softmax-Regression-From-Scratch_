import numpy as np


class SoftmaxRegression:
    def __init__(self,learning_rate,epochs=1000,patience=5,random_state=None):
        self.learning_rate = learning_rate
        self.epochs =epochs
        self.patience = patience
        self.random_state =random_state
        self.theta=None
        self.best_epoh=  None


    def softmax(self,scores):
        # calculte prob for class
        scores =  scores - np.max(scores,axis=1,keepdims=True)
        exp_score= np.exp(scores)
        return exp_score/np.sum(exp_score,axis=1,keepdims=True)
    def cross_entropy(self,probs,y_true):
        # log loss
        probs = np.clip(probs, 1e-15, 1 - 1e-15)
        return np.mean(np.sum(y_true*-np.log(probs),axis=1))
    
    def compute_gradient(self,X,y_true):
        m = len(X)
        scores = X @ self.theta 
        probs  = self.softmax(scores)
        erorr = probs - y_true
        grediant = 1/m*(X.T @ erorr)
        return grediant
    
    def fit(self,X_train,y_train,X_val=None,y_val=None):
        self.valid_loss=[]
        self.trian_loss=[]
        num_calss=  y_train.shape[1]
        n =X_train.shape[1]
        self.theta = np.zeros((n,num_calss))
        min_val_eorr = float('inf')
        best_epoh = None
        best_theta = None
        patience = 0
        for epoch in range(self.epochs):
            # graindt step 
            gradinet = self.compute_gradient(X_train,y_train)
            self.theta = self.theta - self.learning_rate * gradinet
            probs_train  =  self.softmax(X_train @ self.theta)
            train_erorr = self.cross_entropy(probs_train,y_train)
            self.trian_loss.append(train_erorr)
            # valdition loss
            if X_val is not None:
                probs_val  =  self.softmax(X_val @ self.theta)
                val_eorrs = self.cross_entropy(probs_val,y_val)
                self.valid_loss.append(val_eorrs)
            #early stop
                if val_eorrs < min_val_eorr:
                    min_val_eorr = val_eorrs
                    best_epoh = epoch
                    best_theta = self.theta.copy()
                    patience = 0

                else:
                    patience = patience+1
                    if patience >=self.patience:
                        break
        if best_theta is not None:    
            self.theta = best_theta            
            self.best_epoh= best_epoh
            
    def predict_proba(self,X):
        
        score = X @ self.theta 
        return self.softmax(score)
    def predict(self,X):
        proba = self.predict_proba(X)
        return np.argmax(proba,axis=1)        
    def score(self,X,y):
        y_pred= self.predict(X)
        return np.mean(y_pred==y)        
        







