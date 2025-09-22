import mlflow
import pandas
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


import os
import mlflow

# Replace TOKEN with your actual DagsHub token
os.environ["MLFLOW_TRACKING_USERNAME"] = "abuhurairachohan2006"
os.environ["MLFLOW_TRACKING_PASSWORD"] = "4944e23c436549d6c747c21cfc0ad09b161087aa"


# Understanding Auto-log

# 👇 Add these two lines at the top (after imports)
mlflow.set_tracking_uri("https://dagshub.com/abuhurairachohan2006/ML-FLOW.mlflow")
mlflow.set_experiment("huraira")

mlflow.autolog() # Doesnot log file itself....other things are logged

wine = load_wine()
X = wine.data
y = wine.target

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)

n_estimators = 10
max_depth = 3


with mlflow.start_run():
    rf = RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth)
    rf.fit(X_train,y_train)

    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test,y_pred)


    cm = confusion_matrix(y_test,y_pred)
    plt.figure(figsize=(5,5))
    sns.heatmap(cm, annot=True, cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title("Confusion Matrix")
    plt.savefig('CM.png')

    mlflow.log_artifact(__file__)

    # Adding tags and Logging Model

    mlflow.set_tags({'Author':'Huraira','Project':'Classifiation'})

    print(accuracy)
