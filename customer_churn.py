import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split , GridSearchCV , StratifiedKFold
from sklearn.metrics import classification_report ,accuracy_score ,confusion_matrix , ConfusionMatrixDisplay
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline

# Step 1 Data load

df = pd.read_csv('C:/Users/RHVK9153/OneDrive - orange.com/Bureau/Python/Customer-Churn-Prediction/customer_churn.csv')
df
#df.head()

#df.info()

#print(df.shape)

#print(df.isnull().sum())

# Step 2 Handle the columns

df.drop('customerID' , axis=1 , inplace=True)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'] , errors= 'coerce')

df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'] , errors='coerce')


# Step3 handle the target column

df['Churn'] = df['Churn'].map({'No' : 0 , 'Yes' : 1})

#Step4  Target and feature columns

X = df.drop('Churn' , axis=1 )
y = df['Churn']

#Step 5 Train test split

X_train, X_test , y_train , y_test = train_test_split(X,y,test_size=0.2,stratify=y , random_state=42)

#Classifu numerical and categorical columns

numerical_features = X_train.select_dtypes(include=['number']).columns.tolist()

categorical_features = X_train.select_dtypes(include=['object' , 'category']).columns.tolist()

# Step 6 Build preprocessing pipeline

numerical_transformer = Pipeline(steps=[
    ('impute' , SimpleImputer(strategy='median')),
    ('scaler' , StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('impute' , SimpleImputer(strategy='most_frequent')),
    ('onehot' , OneHotEncoder(handle_unknown='ignore'))
])

# Step7 Combine both in preprcessor

preprocessor =  ColumnTransformer(transformers=[
    ('num' , numerical_transformer , numerical_features),
    ('cat' , categorical_transformer,categorical_features)
])

# Step 8 Build ML pipeline

pipeline = Pipeline(steps=[
    ('preprocessor' , preprocessor),
    ('classifier' , RandomForestClassifier(random_state=42))
])


# Step 9 Hyperparameter tuning
param_grid = {
    'classifier__n_estimators' : [50,100],
    'classifier__max_depth' : [None , 10,20],
    'classifier__min_samples_split' : [2,5]
}

# Step 10 cross validation

cv = StratifiedKFold(n_splits=5,shuffle=True)

# Step11 Gridsearchcv

model = GridSearchCV(estimator=pipeline , cv = cv , param_grid=param_grid , scoring='accuracy' , verbose=2)

model.fit(X_train,y_train)

y_pred = model.predict(X_test)

print('Classification report :' , classification_report(y_pred,y_test))

print('Accuracy score :' , accuracy_score(y_pred,y_test))

#Step12 Confusion Matrix

conf_matrix = confusion_matrix(y_pred,y_test)

sns.heatmap(conf_matrix , annot=True,cmap='Blues' , fmt='d')
plt.figure()
plt.title('Confusion Matrix')
plt.xlabel('Actual')
plt.ylabel('Predict')
plt.tight_layout()

plt.show()
