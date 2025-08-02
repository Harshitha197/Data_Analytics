import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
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

class OVOClassifier:
	def __init__(self):
		self.classifiers = {}
		self.classes_ = None

	def fit(self, X, y):
		self.classes_ = np.unique(y)  
		for i, class_1 in enumerate(self.classes_):
			for class_2 in self.classes_[i + 1:]:
				
				binary_X = X[(y == class_1) | (y == class_2)]
				binary_y = y[(y == class_1) | (y == class_2)]

				binary_y = np.where(binary_y == class_1, 1, -1)

				classifier = SVC(kernel='rbf', probability=True)  
				classifier.fit(binary_X, binary_y)

				self.classifiers[(class_1, class_2)] = classifier

	def predict(self, X):
		votes = np.zeros((X.shape[0], len(self.classes_)))
		for (class_1, class_2), classifier in self.classifiers.items():
			
			probabilities = classifier.predict_proba(X)

			class_1_idx = np.where(self.classes_ == class_1)[0][0]
			class_2_idx = np.where(self.classes_ == class_2)[0][0]

			votes[:, class_1_idx] += probabilities[:, 1]  
			votes[:, class_2_idx] += probabilities[:, 0]  

		return self.classes_[np.argmax(votes, axis=1)]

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

ovo_cl = OVOClassifier()
ovo_cl.fit(X_train, Y_train)

y_pred_ovo = ovo_cl.predict(X_test)
# y_pred_ovo_p = label_encoder.inverse_transform(y_pred_ovo)
# pd.DataFrame({'predicted': y_pred_ovo_p}).to_csv('ovo_train.csv', index=False)

accuracy_ovo = accuracy_score(Y_test, y_pred_ovo)
print(f"Accuracy for OVO Classifier: {accuracy_ovo:.4f}")
# accuracy = 0.3641

y_pred_ovo_test = ovo_cl.predict(X_t)
y_pred_ovo_test_p = label_encoder.inverse_transform(y_pred_ovo_test)
pd.DataFrame({'predicted': y_pred_ovo_test_p}).to_csv('ovo.csv', index=False)


# Classification Report

print("Classification Report for OVO Classifier:")
print(classification_report(Y_test, y_pred_ovo))

# cm = confusion_matrix(Y_test, y_pred_ovo)
# plt.figure(figsize=(8, 6))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('Confusion Matrix for OVO Classifier')
# plt.show()


# # Function to plot confusion matrix
# def plot_confusion_matrix(cm, class_label, other_label):
#     plt.figure(figsize=(6, 4))
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[class_label, other_label], yticklabels=[class_label, other_label])
#     plt.xlabel('Predicted')
#     plt.ylabel('True')
#     plt.title(f'Confusion Matrix for {class_label} vs Not {class_label}')
#     plt.show()


# def plot_binary_confusion_matrix(y_true, y_pred, class_label, class_name, label_encoder):
#     # Convert to binary labels: Class A (1) vs Not A (0)
#     y_true_binary = np.where(y_true == class_label, 1, 0)
#     y_pred_binary = np.where(y_pred == class_label, 1, 0)
    
#     # Generate the confusion matrix
#     cm = confusion_matrix(y_true_binary, y_pred_binary)
    
#     # Plot the confusion matrix
#     plt.figure(figsize=(5, 4))
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not ' + class_name, class_name], yticklabels=['Not ' + class_name, class_name])
#     plt.xlabel('Predicted')
#     plt.ylabel('True')
#     plt.title(f'Confusion Matrix for {class_name} vs Not {class_name}')
#     plt.show()

# # Iterate over each class and generate the binary confusion matrix
# for class_label in range(len(label_encoder.classes_)):
#     class_name = label_encoder.inverse_transform([class_label])[0]
#     plot_binary_confusion_matrix(Y_test, y_pred_ovo, class_label, class_name, label_encoder)




# Function to plot the overall confusion matrix
def plot_overall_confusion_matrix(cm, labels, title="Overall Confusion Matrix"):
    plt.subplot(2, 3, 1)  # Place the large confusion matrix on the top-left corner (2x3 grid)
    sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)

# Function to plot binary confusion matrix (for each class vs others)
def plot_binary_confusion_matrix(y_true, y_pred, class_label, class_name, label_encoder, position):
    y_true_binary = np.where(y_true == class_label, 1, 0)
    y_pred_binary = np.where(y_pred == class_label, 1, 0)
    
    # Generate the confusion matrix
    cm = confusion_matrix(y_true_binary, y_pred_binary)
    
    # Plot the confusion matrix in the provided position
    plt.subplot(2, 3, position)  # Each binary confusion matrix is plotted in 2nd, 3rd, 4th, 5th positions
    sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm', xticklabels=['Not ' + class_name, class_name], yticklabels=['Not ' + class_name, class_name])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'{class_name} vs Not {class_name}')

# Prepare to plot all confusion matrices together
plt.figure(figsize=(15, 10))

# Step 1: Plot the overall confusion matrix
overall_cm = confusion_matrix(Y_test, y_pred_ovo)
plot_overall_confusion_matrix(overall_cm, label_encoder.classes_)

# Step 2: Plot the four binary confusion matrices (for each class)
for class_label in range(len(label_encoder.classes_)):
    class_name = label_encoder.inverse_transform([class_label])[0]
    plot_binary_confusion_matrix(Y_test, y_pred_ovo, class_label, class_name, label_encoder, position=class_label + 2)

# Show the combined plot
plt.tight_layout()
plt.show()

