import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt
import seaborn as sns

def preprocess_data(d):
	
	X = d.drop('Segmentation', axis=1) 
	Y = d['Segmentation']
	
	le = LabelEncoder()

	cat_cols = ['Gender', 'Ever_Married', 'Graduated', 'Profession', 'Spending_Score', 'Var_1']
	for col in cat_cols:
		X[col] = le.fit_transform(X[col])

	label_encoder = LabelEncoder()
	Y = label_encoder.fit_transform(Y)
		
	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(X)

	return X_scaled, Y, label_encoder

def test_preprocess(d):
	X = d
	le = LabelEncoder()

	cat_cols = ['Gender', 'Ever_Married', 'Graduated', 'Profession', 'Spending_Score', 'Var_1']
	for col in cat_cols:
		X[col] = le.fit_transform(X[col])

	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(X)

	return X_scaled

class OVOClassifier:
	def __init__(self, X, Y, X_test, Y_test):
		self.classifiers = {}
		self.classes = None
		self.X_train = X
		self.Y_train = Y
		self.X_test = X_test
		self.Y_test = Y_test
		self.fit()
		self.Y_pred = self.predict()

	def fit(self):
		self.classes = np.unique(self.Y_train)  
		for i, cl_1 in enumerate(self.classes):
			for cl_2 in self.classes[i + 1:]:
				
				binary_X = self.X_train[(self.Y_train == cl_1) | (self.Y_train == cl_2)]
				binary_y = self.Y_train[(self.Y_train == cl_1) | (self.Y_train == cl_2)]

				binary_y = np.where(binary_y == cl_1, 1, -1)

				classifier = SVC(kernel='rbf', probability=True)  
				classifier.fit(binary_X, binary_y)

				self.classifiers[(cl_1, cl_2)] = classifier

	def predict(self, X=None):
		if X is None:
			x = self.X_test
		else:
			x = X

		votes = np.zeros((x.shape[0], len(self.classes)))

		for (cl_1, cl_2), classifier in self.classifiers.items():
			P = classifier.predict_proba(x)

			cl_1_idx = np.where(self.classes == cl_1)[0][0]
			cl_2_idx = np.where(self.classes == cl_2)[0][0]

			votes[:, cl_1_idx] += P[:, 1]  
			votes[:, cl_2_idx] += P[:, 0]  

		return self.classes[np.argmax(votes, axis=1)]
	
	def accuracy(self):
		accuracy_ovo = accuracy_score(self.Y_test, self.Y_pred)
		print(f"Accuracy for OVO Classifier: {accuracy_ovo:.4f}")


d_ctr = pd.read_csv("Customer_train.csv")

d_ctr = d_ctr.drop(columns = 'ID')
d_ctr['Var_1'].fillna(d_ctr['Var_1'].mode()[0], inplace=True)
d_ctr['Work_Experience'].fillna(d_ctr['Work_Experience'].median(), inplace=True)
d_ctr['Family_Size'].fillna(d_ctr['Family_Size'].median(), inplace=True)
d_ctr['Age'].fillna(d_ctr['Age'].median(), inplace=True) 
d_ctr['Ever_Married'].fillna(d_ctr['Ever_Married'].mode()[0], inplace=True)
d_ctr['Graduated'].fillna(d_ctr['Graduated'].mode()[0], inplace=True)
d_ctr['Profession'].fillna(d_ctr['Profession'].mode()[0], inplace=True)

X, Y, label_encoder = preprocess_data(d_ctr)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

d_cts = pd.read_csv("Customer_test.csv")

d_cts = d_cts.drop(columns = 'ID')
d_cts['Var_1'].fillna(d_cts['Var_1'].mode()[0], inplace=True)
d_cts['Work_Experience'].fillna(d_cts['Work_Experience'].median(), inplace=True)
d_cts['Family_Size'].fillna(d_cts['Family_Size'].median(), inplace=True)
d_cts['Age'].fillna(d_cts['Age'].median(), inplace=True) 
d_cts['Ever_Married'].fillna(d_cts['Ever_Married'].mode()[0], inplace=True)
d_cts['Graduated'].fillna(d_cts['Graduated'].mode()[0], inplace=True)
d_cts['Profession'].fillna(d_cts['Profession'].mode()[0], inplace=True)

X_t = test_preprocess(d_cts)

ovo_cl = OVOClassifier(X_train, Y_train, X_test, Y_test)
y_pred_ovo_train = ovo_cl.Y_pred
ovo_cl.accuracy()
# accuracy = 0.3668

y_pred_ovo_test = ovo_cl.predict(X_t)
y_pred_ovo_test_p = label_encoder.inverse_transform(y_pred_ovo_test)
pd.DataFrame({'predicted': y_pred_ovo_test_p}).to_csv('ovo.csv', index=False)

def plot_overall_confusion_matrix(cm, labels, title="Overall Confusion Matrix"):
    sns.heatmap(cm, annot=True, fmt='d', cmap='plasma', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)

def plot_individual_confusion_matrix(y_true, y_pred, class_label, class_name, position):
    y_true_binary = np.where(y_true == class_label, 1, 0)
    y_pred_binary = np.where(y_pred == class_label, 1, 0)
    
    cm = confusion_matrix(y_true_binary, y_pred_binary)
    
    plt.subplot(2, 2, position)
    sns.heatmap(cm, annot=True, fmt='d', cmap='plasma', xticklabels=['Not ' + class_name, class_name], yticklabels=['Not ' + class_name, class_name])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'{class_name} vs Not {class_name}')


plt.figure(figsize=(10, 6))
overall_cm = confusion_matrix(Y_test, y_pred_ovo_train)
plot_overall_confusion_matrix(overall_cm, label_encoder.classes_)
plt.savefig('figures/OVO_Overall_Conf_mat.png')

plt.figure(figsize=(10, 6))
for class_label in range(len(label_encoder.classes_)):
    class_name = label_encoder.inverse_transform([class_label])[0]
    plot_individual_confusion_matrix(Y_test, y_pred_ovo_train, class_label, class_name, position=class_label + 1)

plt.tight_layout()
plt.savefig('figures/OVO_Individual_Conf_mat.png')

classification_report_ovo = classification_report(Y_test, y_pred_ovo_train, target_names=label_encoder.classes_)
print("Classification Report for OVO Classifier:\n")
print(classification_report_ovo)
with open("classification_report_ovo.txt", "w") as file:
    file.write(classification_report_ovo)