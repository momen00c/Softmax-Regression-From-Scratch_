import matplotlib.pyplot as plt
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def plot_confuton_matrix(cm):
    plt.matshow(cm, cmap=plt.cm.gray)
    
    plt.show()

def plot_loss(train_error,valid_error=None):
    
    ephocs = np.arange(1,len(train_error)+1)
    plt.plot(ephocs,train_error,'r-',label="Train_Loss")
    if valid_error is not None:
        plt.plot(ephocs,valid_error,'b-',label="val_Loss")
    plt.xlabel('Ephocs')
    plt.ylabel('Loss')
    plt.title("Train and validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()