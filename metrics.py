import numpy as np
import pandas as pd

def confusion_matrix(y_true,y_predict):
    
    if len(y_true) != len(y_predict):
        raise ValueError("y_true and y_predict should have same length")
        
    y_true_new = y_true.copy()
    y_predict_new = y_predict.copy()
    mapping = {}
    classes = np.unique(np.concatenate((y_true, y_predict)))
    for i,value in enumerate(classes):
        mapping[value] = i
    for i in range(len(y_true_new)):
        y_true_new[i] =mapping[y_true_new[i]]
        y_predict_new[i] =mapping[y_predict_new[i]]

    matrix = np.zeros((len(classes),len(classes)),dtype=int)
    for true,pred in zip(y_true_new,y_predict_new):
            matrix[true,pred] +=1  #int((true==pred) or(true !=pred)) # i tryed it when i was tinking hahaha
    return matrix,classes


def support(cm):    
    support = np.sum(cm,axis=1,keepdims=True)
    return  support.reshape(-1)

def tp(cm):
    return np.diag(cm)

def fp(cm):
   return np.sum(cm,axis=0)-tp(cm) 
def fn(cm):
    return support(cm) -tp(cm) 
def precision(cm):
     return  tp(cm)/(tp(cm)+fp(cm)+1e-8)
def recall(cm):
     return  tp(cm)/(tp(cm)+fn(cm)+1e-8)
def f1_score(cm):
    p = precision(cm)
    r = recall(cm)
    return 2 * p * r /(p + r + 1e-8)


def classification_report(y_true, y_pred):
    cm,classes = confusion_matrix(y_true,y_pred)
    pre = precision(cm)
    reca = recall(cm)
    f1 = f1_score(cm)
    supp = support(cm)
    classes = [f"Class {cal}"for cal in classes ]
    return pd.DataFrame({"precision":np.round(pre,3),"recall":np.round(reca,3),"f1_score":np.round(f1,3),"support":supp},index=classes)