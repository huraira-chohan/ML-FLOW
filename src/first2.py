import mlflow
import pandas
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import dagshub
dagshub.init(repo_owner='abuhurairachohan2006', repo_name='ML-FLOW', mlflow=True)

# import mlflow
# with mlflow.start_run():
#   mlflow.log_param('parameter name', 'value')
#   mlflow.log_metric('metric name', 1)


mlflow.set_tracking_uri("https://dagshub.com/abuhurairachohan2006/ML-FLOW.mlflow")
mlflow.set_experiment("huraira2")



wine = load_wine()
X = wine.data
y = wine.target

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)

n_estimators = 3
max_depth = 10


with mlflow.start_run():
    rf = RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth)
    rf.fit(X_train,y_train)

    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test,y_pred)

    mlflow.log_metric('accuracy',accuracy)
    mlflow.log_param('max_depth',max_depth)
    mlflow.log_param('n_estimators',n_estimators)


    cm = confusion_matrix(y_test,y_pred)
    plt.figure(figsize=(5,5))
    sns.heatmap(cm, annot=True, cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title("Confusion Matrix")
    plt.savefig('CM.png')


    # Logging confusion matrix as artifact :
    mlflow.log_artifact('CM.png')
    mlflow.log_artifact(__file__)

    # Adding tags 

    mlflow.set_tags({'Author':'Huraira','Project':'Classifiation'})


    # Logging model but dagshub doesnt support so using pkl file
    # mlflow.sklearn.log_model(rf,name='Random-Forest')
    joblib.dump(rf, "model.pkl")
    mlflow.log_artifact("model.pkl")


    print(accuracy)
