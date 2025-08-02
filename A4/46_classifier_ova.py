import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

def preprocess_data(d):
	
	X = d.drop('Segmentation', axis=1) 
	Y = d['Segmentation']
	
	le = LabelEncoder()

	categorical_columns = ['Gender', 'Ever_Married', 'Graduated', 'Profession', 'Spending_Score', 'Var_1']
	for col in categorical_columns:
		X[col] = le.fit_transform(X[col])

	label_encoder = LabelEncoder()
	Y = label_encoder.fit_transform(Y)
		
	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(X)

	return X_scaled, Y, label_encoder

def test_preprocess(d):
	X = d
	le = LabelEncoder()

	categorical_columns = ['Gender', 'Ever_Married', 'Graduated', 'Profession', 'Spending_Score', 'Var_1']
	for col in categorical_columns:
		X[col] = le.fit_transform(X[col])

	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(X)

	return X_scaled

class OVAClassifier:
	def __init__(self):
		self.classifiers = {}
		self.classes_ = None

	def fit(self, X, y):
		self.classes_ = np.unique(y)
		for class_ in self.classes_:
			binary_y = np.where(y == class_, 1, -1)
			
			classifier = SVC(kernel='rbf', probability=True)  
			classifier.fit(X, binary_y)
			
			self.classifiers[class_] = classifier

	def predict(self, X):
		class_probabilities = np.zeros((X.shape[0], len(self.classes_)))
		for idx, class_ in enumerate(self.classes_):
			classifier = self.classifiers[class_]
			probabilities = classifier.predict_proba(X)[:, 1]  
			class_probabilities[:, idx] = probabilities
		
		return self.classes_[np.argmax(class_probabilities, axis=1)]
	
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

ova_cl = OVAClassifier()
ova_cl.fit(X_train, Y_train)

y_pred_ova = ova_cl.predict(X_test)
# y_pred_ova_p = label_encoder.inverse_transform(y_pred_ova)
# pd.DataFrame({'predicted': y_pred_ova_p}).to_csv('ova_train.csv', index=False)

accuracy_ova = accuracy_score(Y_test, y_pred_ova)
print(f"Accuracy for OVA Classifier: {accuracy_ova:.4f}")
# accuracy = 0.3560

y_pred_ova_test = ova_cl.predict(X_t)
y_pred_ova_test_p = label_encoder.inverse_transform(y_pred_ova_test)
pd.DataFrame({'predicted': y_pred_ova_test_p}).to_csv('ova.csv', index=False)


#----------------------------------------------------- classification report--------------------------------------------------------------------

print("Classification Report for OVA Classifier:")
print(classification_report(Y_test, y_pred_ova))

cm = confusion_matrix(Y_test, y_pred_ova)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix for OVA Classifier')
plt.show()


#meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow meow