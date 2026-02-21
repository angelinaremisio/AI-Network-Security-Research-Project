# Here we list all the modules we want to import
from google.colab import drive
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn import neighbors
from sklearn.neighbors import NearestNeighbors
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Here we import our data from google drive

drive.mount('/content/drive')

Path_to_data = '/content/drive/MyDrive/data/'

col_names = ["A1","A2","A3","A4","A5",
    "A6","A7","A8","A9","A10","A11",
    "A12","A13","A14","A15","A16",
    "A17","A18","A19","A20",
    "A21","A22","A23","A24","A25",
    "A26","A27","A28","A29",
    "A30","A31","A32","A33",
    "A34","A35","A36",
    "A37","A38","A39",
    "A40","A41","A42","A43"]

# 0,tcp,http,SF,181,5450,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,8,8,0.00,0.00,0.00,0.00,1.00,0.00,0.00,9,9,1.00,0.00,0.11,0.00,0.00,0.00,0.00,0.00,normal.

#df
dataset = pd.read_csv("/content/drive/MyDrive/data/kddcup.data_10_percent_corrected", header=None, names=col_names)
dataframe = pd.DataFrame(dataset)

dataframe['MASK'] = dataframe['A42']
print(dataframe['MASK'].value_counts())

target = dataframe['A42']

#Import from larger dataset to duplicate minority label

dataset2 = pd.read_csv("/content/drive/MyDrive/data/kddcup.data.corrected", header=None, names=col_names)
dataframe2 = pd.DataFrame(dataset2)

print(dataframe2)

mask = dataframe2['A42'] == 'normal.'
newest_dataframe = pd.concat([dataframe, dataframe2[mask].head(300000)], ignore_index=True)

import matplotlib
import matplotlib.pyplot as plt

plt.clf()
plt.figure(figsize=(12,8))
params = {'axes.titlesize':'18',
          'xtick.labelsize':'14',
          'ytick.labelsize':'14'}
matplotlib.rcParams.update(params)
plt.title('Distribution of attacks')
#df.plot(kind='barh')
newest_dataframe['A42'].value_counts().apply(np.log).plot(kind='barh')

plt.show()

newest_dataframe['A42'] = LabelEncoder().fit_transform(newest_dataframe['A42'].astype('str'))
target = newest_dataframe.iloc[:,41].values

newest_dataframe['A2'] = LabelEncoder().fit_transform(newest_dataframe['A2'].astype('str'))
target2 = newest_dataframe.iloc[:,1].values

newest_dataframe['A3'] = LabelEncoder().fit_transform(newest_dataframe['A3'].astype('str'))
target3 = newest_dataframe.iloc[:,2].values

newest_dataframe['A4'] = LabelEncoder().fit_transform(newest_dataframe['A4'].astype('str'))
target4 = newest_dataframe.iloc[:,3].values

newest_dataframe=newest_dataframe.drop(['A2', 'A3', 'A4', 'A43'],axis=1)

newest_dataframe.insert(1,'A2',target2)
newest_dataframe.insert(2,'A3',target3)
newest_dataframe.insert(3,'A4',target4)

#remove .map for multiple labels
newest_dataframe['MASK'] = newest_dataframe['A42']

print(newest_dataframe['MASK'].value_counts())

target = newest_dataframe['MASK']

print(newest_dataframe)


#actual program code

#train n test data

X_train, X_test, y_train, y_test = train_test_split(newest_dataframe, target, test_size=0.2)

print(y_test.value_counts())
num_of_labels = y_test.nunique()
labels = []
print(num_of_labels)


for i in range(0, num_of_labels):
  labels.append(i)

print(labels)

# KNN model

knn_model = KNeighborsClassifier()
knn_model.fit(X_train, y_train)

y_pred = knn_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)

precision = metrics.precision_score(y_test, y_pred, pos_label='positive', average='micro')
print(precision)

sensitivity_recall = metrics.recall_score(y_test, y_pred, pos_label='positive', average='micro')
print(sensitivity_recall)

fig, ax = plt.subplots(figsize=(15, 15))
confusion_matrix = metrics.confusion_matrix(y_test, y_pred)
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels = labels)

cm_display.plot()
plt.show()

#XGBoost

#print(set(y_train))

dmatrix_train = xgb.DMatrix(data=X_train, label=y_train)
dmatrix_test = xgb.DMatrix(data=X_test,label=y_test)

learning_objective = {'objective':'multi:softmax', 'num_class':23} #change from binary:logistic to softmax label when implementing more labels
model = xgb.train(params= learning_objective, dtrain= dmatrix_train)

y_pred = model.predict(dmatrix_test)
round_test_predictions = [round(p) for p in y_pred]
accuracy = accuracy_score(y_test, round_test_predictions)
print(accuracy)

#print(y_pred)

#print(set(y_test))
#print(set(y_pred))

precision = metrics.precision_score(y_test, round_test_predictions, pos_label='positive', average='micro')
print(precision)

sensitivity_recall = metrics.recall_score(y_test, round_test_predictions, pos_label='positive', average='micro')
print(sensitivity_recall)

fig, ax = plt.subplots(figsize=(15, 15))
confusion_matrix = metrics.confusion_matrix(y_test, round_test_predictions)
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels = labels)

cm_display.plot() #ax=ax
plt.show()

#Random Forest

model = RandomForestClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)

precision = metrics.precision_score(y_test, y_pred, pos_label='positive', average='micro')
print(precision)

sensitivity_recall = metrics.recall_score(y_test, y_pred, pos_label='positive', average='micro')
print(sensitivity_recall)

fig, ax = plt.subplots(figsize=(15, 15))
confusion_matrix = metrics.confusion_matrix(y_test, y_pred)
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels = labels)

cm_display.plot()
plt.show()