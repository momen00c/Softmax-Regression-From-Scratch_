import numpy as np
# to load data
from sklearn.datasets import load_digits
# local Imports
from models.softmax import SoftmaxRegression
from preprocessing import Standardize, OneHotEncode, add_bias
from model_selection import train_vaild_test_split
from metrics import confusion_matrix,classification_report
from visualization import plot_loss,plot_confuton_matrix


digits =load_digits()
X = digits.data
y = digits.target
print("=" * 50)
print("Softmax Regression From Scratch")
print("=" * 50)
print("Dataset : Digits")
print(f"Samples : {len(X)}")
print(f"Classes : {len(np.unique(y))}")
X_train,X_val,X_test,y_train,y_val,y_test = train_vaild_test_split(X,y,valid_raito=0.15,test_raito=0.15,random_state=70)

scaler = Standardize()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

X_train = add_bias().transform(X_train)
X_val = add_bias().transform(X_val)
X_test = add_bias().transform(X_test)

encoder = OneHotEncode()

y_train_trans = encoder.fit_transform(y_train)
y_val_trans = encoder.transform(y_val)

model = SoftmaxRegression(learning_rate=0.1,epochs=50000,patience=20)
model.fit(X_train,y_train_trans,X_val,y_val_trans)
y_pred =model.predict(X_test)
train_loss = model.trian_loss
valid_loss = model.valid_loss
print("\n===== My Softmax Model =====")
print("Best epoch:", model.best_epoh)
print("Train accuracy:", model.score(X_train, y_train))
print("Validation accuracy:", model.score(X_val, y_val))
print("Test accuracy:", model.score(X_test, y_test))
print("=====classification_report=====")
print(classification_report(y_test,y_pred))

print("=====confusion_matrix=====")
print(confusion_matrix(y_test,y_pred))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
m = LogisticRegression()
m.fit(X_train,y_train)
y_pred_m = m.predict(X_test)
print("\n===== Scikit-learn Logistic Regression =====")
print("=====classification_report=====")
print(classification_report(y_test,y_pred_m))
print(f"Sklearn Accuracy  : {accuracy_score(y_test, y_pred_m):.4f}")
print(f"My Model Accuracy : {model.score(X_test, y_test):.4f}")

plot_loss(train_loss,valid_loss)
