#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Veri setini oku
data = pd.read_csv("C:\\Users\\kahra\\Desktop\\253k70k.csv")

# Veri setini X (özellikler) ve y (etiketler) olarak ayır
X = data.drop('cardio', axis=1)
y = data['cardio']

# Veri setini eğitim ve test setlerine ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Özellikleri standartlaştır
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model 1: Lojistik Regresyon
lr_model = LogisticRegression()
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_accuracy = accuracy_score(y_test, lr_pred)
print("Lojistik Regresyon Doğruluk:", lr_accuracy)

# Model 2: Karar Ağacı
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train_scaled, y_train)
dt_pred = dt_model.predict(X_test_scaled)
dt_accuracy = accuracy_score(y_test, dt_pred)
print("Karar Ağacı Doğruluk:", dt_accuracy)

# Model 3: Rastgele Orman
rf_model = RandomForestClassifier()
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)
rf_accuracy = accuracy_score(y_test, rf_pred)
print("Rastgele Orman Doğruluk:", rf_accuracy)

# Model 4: Destek Vektör Makinesi
svm_model = SVC()
svm_model.fit(X_train_scaled, y_train)
svm_pred = svm_model.predict(X_test_scaled)
svm_accuracy = accuracy_score(y_test, svm_pred)
print("Destek Vektör Makinesi Doğruluk:", svm_accuracy)


# In[ ]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from keras.models import Sequential
from keras.layers import Dense
from keras.wrappers.scikit_learn import KerasClassifier

# Veri setini oku
data = pd.read_csv("C:\\Users\\kahra\\Desktop\\253k70k.csv")

# Veri setini X (özellikler) ve y (etiketler) olarak ayır
X = data.drop('cardio', axis=1)
y = data['cardio']

# Veri setini eğitim ve test setlerine ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Özellikleri standartlaştır
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model 1: Lojistik Regresyon
lr_model = LogisticRegression()
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_accuracy = accuracy_score(y_test, lr_pred)
lr_precision = precision_score(y_test, lr_pred)
lr_recall = recall_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)
print("Lojistik Regresyon:")
print("Doğruluk:", lr_accuracy)
print("Precision:", lr_precision)
print("Recall:", lr_recall)
print("F-measure:", lr_f1)

# Model 2: Karar Ağacı
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train_scaled, y_train)
dt_pred = dt_model.predict(X_test_scaled)
dt_accuracy = accuracy_score(y_test, dt_pred)
dt_precision = precision_score(y_test, dt_pred)
dt_recall = recall_score(y_test, dt_pred)
dt_f1 = f1_score(y_test, dt_pred)
print("\nKarar Ağacı:")
print("Doğruluk:", dt_accuracy)
print("Precision:", dt_precision)
print("Recall:", dt_recall)
print("F-measure:", dt_f1)

# Model 3: Rastgele Orman
rf_model = RandomForestClassifier()
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)
print("\nRastgele Orman:")
print("Doğruluk:", rf_accuracy)
print("Precision:", rf_precision)
print("Recall:", rf_recall)
print("F-measure:", rf_f1)

# Model 4: Deep Learning
def create_model():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train_scaled.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

dl_model = KerasClassifier(build_fn=create_model, epochs=10, batch_size=32, verbose=0)
dl_model.fit(X_train_scaled, y_train)
dl_pred = dl_model.predict(X_test_scaled)
dl_accuracy = accuracy_score(y_test, dl_pred)
dl_precision = precision_score(y_test, dl_pred)
dl_recall = recall_score(y_test, dl_pred)
dl_f1 = f1_score(y_test, dl_pred)
print("\nDeep Learning:")
print("Doğruluk:", dl_accuracy)
print("Precision:", dl_precision)
print("Recall:", dl_recall)
print("F-measure:", dl_f1)

# Model 5: Ensemble (Voting Classifier)
ensemble_model = VotingClassifier(estimators=[('lr', lr_model), ('dt', dt_model), ('rf', rf_model)], voting='hard')
ensemble_model.fit(X_train_scaled, y_train)
ensemble_pred = ensemble_model.predict(X_test_scaled)
ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
ensemble_precision = precision_score(y_test, ensemble_pred)
ensemble_recall = recall_score(y_test, ensemble_pred)
ensemble_f1 = f1_score(y_test, ensemble_pred)
print("\nEnsemble (Voting Classifier):")
print("Doğruluk:", ensemble_accuracy)
print("Precision:", ensemble_precision)
print("Recall:", ensemble_recall)
print("F-measure:", ensemble_f1)

# Görselleştirme
results = pd.DataFrame({
    'Model': ['Lojistik Regresyon', 'Karar Ağacı', 'Rastgele Orman', 'Deep Learning', 'Ensemble'],
    'Accuracy': [lr_accuracy, dt_accuracy, rf_accuracy, dl_accuracy, ensemble_accuracy],
    'Precision': [lr_precision, dt_precision, rf_precision, dl_precision, ensemble_precision],
    'Recall': [lr_recall, dt_recall, rf_recall, dl_recall, ensemble_recall],
    'F-measure': [lr_f1, dt_f1, rf_f1, dl_f1, ensemble_f1]
})

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='Accuracy', data=results, palette='viridis')
plt.title('Model Doğruluğu')
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='Precision', data=results, palette='magma')
plt.title('Model Precision')
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='Recall', data=results, palette='plasma')
plt.title('Model Recall')
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='F-measure', data=results, palette='inferno')
plt.title('Model F-measure')
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.show()


# In[1]:


get_ipython().system('pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib seaborn')


# In[3]:


import pandas as pd
import numpy as np

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Temizlenmiş verinin özetini göster
print(data.describe())


# In[4]:


from imblearn.over_sampling import SMOTE

X = data.drop(columns=['cardio'])
y = data['cardio']

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# SMOTE sonrası sınıf dağılımını göster
print(f'SMOTE sonrası sınıf dağılımı: {np.bincount(y_res)}')


# In[5]:


from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.3, random_state=42)

# Modelleri tanımlama
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier()
}

# Modellerin eğitim ve değerlendirilmesi
results = {}

for model_name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results[model_name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'Confusion Matrix': confusion_matrix(y_test, y_pred)
    }

# Sonuçları gösterme
for model_name, metrics in results.items():
    print(f'\n{model_name}')
    for metric_name, value in metrics.items():
        if metric_name != 'Confusion Matrix':
            print(f'{metric_name}: {value:.4f}')


# In[6]:


# Confusion Matrix görselleştirmesi
fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(15, 15))
axes = axes.flatten()

for i, (model_name, metrics) in enumerate(results.items()):
    cm = metrics['Confusion Matrix']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=axes[i], xticks_rotation='vertical')
    axes[i].set_title(model_name)

plt.tight_layout()
plt.show()

# Performans metriklerinin görselleştirilmesi
metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

metrics_df.plot(kind='bar', figsize=(10, 6))
plt.title('Model Performance Metrics')
plt.xlabel('Models')
plt.ylabel('Scores')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[8]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Temizlenmiş verinin özetini göster
print(data.describe())

# Veri dengeleme
X = data.drop(columns=['cardio'])
y = data['cardio']

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# SMOTE sonrası sınıf dağılımını göster
print(f'SMOTE sonrası sınıf dağılımı: {np.bincount(y_res)}')

# Verinin yeni boyutlarını göster
print(f'Yeni veri seti boyutu: {X_res.shape}')

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.3, random_state=42)

# Eğitim ve test setlerinin boyutlarını göster
print(f'Eğitim seti boyutu: {X_train.shape}')
print(f'Test seti boyutu: {X_test.shape}')

# Modelleri tanımlama
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier()
}

# Modellerin eğitim ve değerlendirilmesi
results = {}

for model_name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results[model_name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'Confusion Matrix': confusion_matrix(y_test, y_pred)
    }

# Sonuçları gösterme
for model_name, metrics in results.items():
    print(f'\n{model_name}')
    for metric_name, value in metrics.items():
        if metric_name != 'Confusion Matrix':
            print(f'{metric_name}: {value:.4f}')

# Confusion Matrix görselleştirmesi
fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(15, 15))
axes = axes.flatten()

for i, (model_name, metrics) in enumerate(results.items()):
    cm = metrics['Confusion Matrix']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=axes[i], xticks_rotation='vertical')
    axes[i].set_title(model_name)

plt.tight_layout()
plt.show()

# Performans metriklerinin görselleştirilmesi
metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

metrics_df.plot(kind='bar', figsize=(10, 6))
plt.title('Model Performance Metrics')
plt.xlabel('Models')
plt.ylabel('Scores')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[6]:


pip install --user scikeras[tensorflow]


# In[7]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt
import seaborn as sns

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Temizlenmiş verinin özetini göster
print(data.describe())

# Veri dengeleme
X = data.drop(columns=['cardio'])
y = data['cardio']

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# SMOTE sonrası sınıf dağılımını göster
print(f'SMOTE sonrası sınıf dağılımı: {np.bincount(y_res)}')

# Verinin yeni boyutlarını göster
print(f'Yeni veri seti boyutu: {X_res.shape}')

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.3, random_state=42)

# Modelleri tanımlama
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB()
}

# Modellerin eğitim ve değerlendirilmesi
results = {}

for model_name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results[model_name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'Confusion Matrix': confusion_matrix(y_test, y_pred)
    }

# Sonuçları gösterme
for model_name, metrics in results.items():
    print(f'\n{model_name}')
    for metric_name, value in metrics.items():
        if metric_name != 'Confusion Matrix':
            print(f'{metric_name}: {value:.4f}')

# Confusion Matrix görselleştirmesi
fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(15, 20))
axes = axes.flatten()

for i, (model_name, metrics) in enumerate(results.items()):
    cm = metrics['Confusion Matrix']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=axes[i], xticks_rotation='vertical')
    axes[i].set_title(model_name)

plt.tight_layout()
plt.show()

# Performans metriklerinin görselleştirilmesi
metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

metrics_df.plot(kind='bar', figsize=(12, 8))
plt.title('Model Performance Metrics')
plt.xlabel('Models')
plt.ylabel('Scores')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[8]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_selection import RFE
import matplotlib.pyplot as plt

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Temizlenmiş verinin özetini göster
print(data.describe())

# Veri ve etiketleri ayırma
X = data.drop(columns=['cardio'])
y = data['cardio']

# Veri dengeleme
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# SMOTE sonrası sınıf dağılımını göster
print(f'SMOTE sonrası sınıf dağılımı: {np.bincount(y_res)}')

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.3, random_state=42)

# Özellikleri ölçeklendirme
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Özellik seçimi (RFE ile)
model = RandomForestClassifier()
rfe = RFE(model, n_features_to_select=10)
fit = rfe.fit(X_train_scaled, y_train)

selected_features = fit.support_
X_train_selected = X_train_scaled[:, selected_features]
X_test_selected = X_test_scaled[:, selected_features]

# Modelleri tanımlama
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB()
}

# Hiperparametre arama aralıkları
param_grids = {
    'Random Forest': {
        'n_estimators': [100, 200, 300],
        'max_features': ['auto', 'sqrt'],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    'Gradient Boosting': {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 4, 5]
    },
    'XGBoost': {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 4, 5]
    },
    'KNN': {
        'n_neighbors': [3, 5, 7, 9],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }
}

# Hiperparametre optimizasyonu ve model eğitimi
best_models = {}
for model_name, model in models.items():
    if model_name in param_grids:
        grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
        grid_search.fit(X_train_selected, y_train)
        best_models[model_name] = grid_search.best_estimator_
    else:
        model.fit(X_train_selected, y_train)
        best_models[model_name] = model

# Modellerin değerlendirilmesi
results = {}
for model_name, model in best_models.items():
    y_pred = model.predict(X_test_selected)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results[model_name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'Confusion Matrix': confusion_matrix(y_test, y_pred)
    }

# Sonuçları gösterme
for model_name, metrics in results.items():
    print(f'\n{model_name}')
    for metric_name, value in metrics.items():
        if metric_name != 'Confusion Matrix':
            print(f'{metric_name}: {value:.4f}')

# Confusion Matrix görselleştirmesi
fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(15, 15))
axes = axes.flatten()

for i, (model_name, metrics) in enumerate(results.items()):
    cm = metrics['Confusion Matrix']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=axes[i], xticks_rotation='vertical')
    axes[i].set_title(model_name)

plt.tight_layout()
plt.show()

# Performans metriklerinin görselleştirilmesi
metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

metrics_df.plot(kind='bar', figsize=(15, 10))
plt.title('Model Performance Metrics')
plt.xlabel('Models')
plt.ylabel('Scores')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[9]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_selection import RFE
import matplotlib.pyplot as plt
import seaborn as sns

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Temizlenmiş verinin özetini göster
print(data.describe())

# Veri ve etiketleri ayırma
X = data.drop(columns=['cardio'])
y = data['cardio']

# Veri dengeleme (ADASYN)
adasyn = ADASYN(random_state=42)
X_res, y_res = adasyn.fit_resample(X, y)

# ADASYN sonrası sınıf dağılımını göster
print(f'ADASYN sonrası sınıf dağılımı: {np.bincount(y_res)}')

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.3, random_state=42)

# Özellikleri ölçeklendirme
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Özellik seçimi (RFE ile)
model = RandomForestClassifier()
rfe = RFE(model, n_features_to_select=10)
fit = rfe.fit(X_train_scaled, y_train)

selected_features = fit.support_
X_train_selected = X_train_scaled[:, selected_features]
X_test_selected = X_test_scaled[:, selected_features]

# Modelleri tanımlama
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB()
}

# Hiperparametre arama aralıkları
param_grids = {
    'Random Forest': {
        'n_estimators': [100, 200, 300],
        'max_features': ['auto', 'sqrt'],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    'Gradient Boosting': {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 4, 5]
    },
    'XGBoost': {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 4, 5]
    },
    'KNN': {
        'n_neighbors': [3, 5, 7, 9],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }
}

# Hiperparametre optimizasyonu ve model eğitimi
best_models = {}
for model_name, model in models.items():
    if model_name in param_grids:
        grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
        grid_search.fit(X_train_selected, y_train)
        best_models[model_name] = grid_search.best_estimator_
    else:
        model.fit(X_train_selected, y_train)
        best_models[model_name] = model

# Modellerin değerlendirilmesi
results = {}
for model_name, model in best_models.items():
    # Çapraz doğrulama
    cv_scores = cross_val_score(model, X_train_selected, y_train, cv=5)
    y_pred = model.predict(X_test_selected)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, model.predict_proba(X_test_selected)[:, 1])
    
    results[model_name] = {
        'CV Accuracy': cv_scores.mean(),
        'Test Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1,
        'AUC': auc,
        'Confusion Matrix': confusion_matrix(y_test, y_pred)
    }

# Sonuçları gösterme
for model_name, metrics in results.items():
    print(f'\n{model_name}')
    for metric_name, value in metrics.items():
        if metric_name != 'Confusion Matrix':
            print(f'{metric_name}: {value:.4f}')

# Confusion Matrix görselleştirmesi
fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(15, 15))
axes = axes.flatten()

for i, (model_name, metrics) in enumerate(results.items()):
    cm = metrics['Confusion Matrix']
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=axes[i], xticks_rotation='vertical')
    axes[i].set_title(model_name)

plt.tight_layout()
plt.show()

# Performans metriklerinin görselleştirilmesi
metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

fig, ax = plt.subplots(figsize=(15, 10))
metrics_df.drop(columns=['CV Accuracy']).plot(kind='bar', ax=ax)
plt.title('Model Performance Metrics')
plt.xlabel('Models')
plt.ylabel('Scores')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()

# AUC ROC eğrilerinin görselleştirilmesi
fig, ax = plt.subplots(figsize=(10, 8))
for model_name, model in best_models.items():
    y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curves')
plt.legend(loc='lower right')
plt.show()


# In[11]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_selection import RFE
import matplotlib.pyplot as plt
import seaborn as sns

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Temizlenmiş verinin özetini göster
print(data.describe())

# Veri ve etiketleri ayırma
X = data.drop(columns=['cardio'])
y = data['cardio']

# Modelleri tanımlama
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB()
}

# Hiperparametre arama aralıkları
param_grids = {
    'Random Forest': {
        'n_estimators': [100, 200, 300],
        'max_features': ['auto', 'sqrt'],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    'Gradient Boosting': {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 4, 5]
    },
    'XGBoost': {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 4, 5]
    },
    'KNN': {
        'n_neighbors': [3, 5, 7, 9],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }
}

def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    
    for model_name, model in models.items():
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        # Çapraz doğrulama
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=5)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models

def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(15, 15))
    axes = axes.flatten()

    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')

    plt.tight_layout()
    plt.show()

def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

    fig, ax = plt.subplots(figsize=(15, 10))
    metrics_df.drop(columns=['CV Accuracy']).plot(kind='bar', ax=ax)
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xlabel('Models')
    plt.ylabel('Scores')
    plt.xticks(rotation=45)
    plt.legend(loc='best')
    plt.show()

def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.show()

# Orijinal Veri Seti
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Özellikleri ölçeklendirme
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Özellik seçimi (RFE ile)
model = RandomForestClassifier()
rfe = RFE(model, n_features_to_select=10)
fit = rfe.fit(X_train_scaled, y_train)

selected_features = fit.support_
X_train_selected = X_train_scaled[:, selected_features]
X_test_selected = X_test_scaled[:, selected_features]

# Orijinal Veri Seti ile Model Eğitimi ve Değerlendirme
results_original, best_models_original = evaluate_models(X_train_selected, X_test_selected, y_train, y_test)
plot_confusion_matrices(results_original, title_prefix='Original')
plot_performance_metrics(results_original, title_prefix='Original')
plot_roc_curves(results_original, best_models_original, X_test_selected, y_test, title_prefix='Original')

# SMOTE ile Veri Dengeleme
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X, y)

X_train_smote, X_test_smote, y_train_smote, y_test_smote = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)
X_train_smote_scaled = scaler.fit_transform(X_train_smote)
X_test_smote_scaled = scaler.transform(X_test_smote)
X_train_smote_selected = X_train_smote_scaled[:, selected_features]
X_test_smote_selected = X_test_smote_scaled[:, selected_features]

results_smote, best_models_smote = evaluate_models(X_train_smote_selected, X_test_smote_selected, y_train_smote, y_test_smote)
plot_confusion_matrices(results_smote, title_prefix='SMOTE')
plot_performance_metrics(results_smote, title_prefix='SMOTE')
plot_roc_curves(results_smote, best_models_smote, X_test_smote_selected, y_test_smote, title_prefix='SMOTE')

# ADASYN ile Veri Dengeleme
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X, y)

X_train_adasyn, X_test_adasyn, y_train_adasyn, y_test_adasyn = train_test_split(X_adasyn, y_adasyn, test_size=0.3, random_state=42)
X_train_adasyn_scaled = scaler.fit_transform(X_train_adasyn)
X_test_adasyn_scaled = scaler.transform(X_test_adasyn)
X_train_adasyn_selected = X_train_adasyn_scaled[:, selected_features]
X_test_adasyn_selected = X_test_adasyn_scaled[:, selected_features]

results_adasyn, best_models_adasyn = evaluate_models(X_train_adasyn_selected, X_test_adasyn_selected, y_train_adasyn, y_test_adasyn)
plot_confusion_matrices(results_adasyn, title_prefix='ADASYN')
plot_performance_metrics(results_adasyn, title_prefix='ADASYN')
plot_roc_curves(results_adasyn, best_models_adasyn, X_test_adasyn_selected, y_test_adasyn, title_prefix='ADASYN')


# In[14]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_selection import RFE
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.exceptions import UndefinedMetricWarning
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Temizlenmiş verinin özetini göster
print(data.describe())

# Veri dengeleme (SMOTE, ADASYN ve orijinal)
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standartlaştırma
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_scaled, y)

# ADASYN
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X_scaled, y)

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_smote_train, X_smote_test, y_smote_train, y_smote_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)
X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test = train_test_split(X_adasyn, y_adasyn, test_size=0.3, random_state=42)

# Model tanımlama
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB()
}

# Hiperparametre arama için gridler
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
}

# Performans değerlendirme
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    
    for model_name, model in models.items():
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        # Çapraz doğrulama
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models

def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

    fig, ax = plt.subplots(figsize=(15, 10))
    metrics_df.drop(columns=['CV Accuracy']).plot(kind='bar', ax=ax)
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xlabel('Models')
    plt.ylabel('Scores')
    plt.xticks(rotation=45)
    plt.legend(loc='best')
    plt.show()

def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(15, 15))
    axes = axes.flatten()

    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')

    plt.tight_layout()
    plt.show()

def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.show()

# Orijinal veri seti ile model değerlendirmesi
print("Evaluating models with original dataset...")
original_results, original_best_models = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')

# SMOTE veri seti ile model değerlendirmesi
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models = evaluate_models(X_smote_train, X_smote_test, y_smote_train, y_smote_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_smote_test, y_smote_test, title_prefix='SMOTE')

# ADASYN veri seti ile model değerlendirmesi
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models = evaluate_models(X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_adasyn_test, y_adasyn_test, title_prefix='ADASYN')


# In[ ]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_selection import RFE
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.exceptions import UndefinedMetricWarning
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Temizlenmiş verinin özetini göster
print(data.describe())

# Veri dengeleme (SMOTE, ADASYN ve orijinal)
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standartlaştırma
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_scaled, y)

# ADASYN
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X_scaled, y)

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_smote_train, X_smote_test, y_smote_train, y_smote_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)
X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test = train_test_split(X_adasyn, y_adasyn, test_size=0.3, random_state=42)

# Model tanımlama
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'SVM': SVC(probability=True)
}

# Hiperparametre arama için gridler
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'SVM': {'C': [0.01, 0.1, 1, 10], 'kernel': ['linear', 'rbf']}
}

# Performans değerlendirme
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    
    for model_name, model in models.items():
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        # Çapraz doğrulama
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models

def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T
    metrics_df = metrics_df[['CV Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC']]
    
    plt.figure(figsize=(12, 8))
    sns.barplot(data=metrics_df, palette='viridis')
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xticks(rotation=45)
    plt.show()

def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
    axes = axes.flatten()
    
    for idx, (model_name, metrics) in enumerate(results.items()):
        ConfusionMatrixDisplay(confusion_matrix=metrics['Confusion Matrix']).plot(ax=axes[idx], cmap='viridis')
        axes[idx].title.set_text(f'{title_prefix} {model_name}')
    
    plt.tight_layout()
    plt.show()

def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    plt.figure(figsize=(12, 8))
    
    for model_name, model in best_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} ROC Curves')
    plt.legend()
    plt.show()

# Orijinal veri seti ile model değerlendirmesi
print("Evaluating models with original dataset...")
original_results, original_best_models = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')

# SMOTE veri seti ile model değerlendirmesi
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models = evaluate_models(X_smote_train, X_smote_test, y_smote_train, y_smote_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_smote_test, y_smote_test, title_prefix='SMOTE')

# ADASYN veri seti ile model değerlendirmesi
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models = evaluate_models(X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_adasyn_test, y_adasyn_test, title_prefix='ADASYN')


# In[7]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Temizlenmiş verinin özetini göster
print(data.describe())

# Orijinal veri setini eğitim ve test setlerine ayırma
X = data.drop(columns=['cardio'])
y = data['cardio']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# SMOTE ve ADASYN uygulama
smote = SMOTE(random_state=42)
X_smote_train, y_smote_train = smote.fit_resample(X_train, y_train)
adasyn = ADASYN(random_state=42)
X_adasyn_train, y_adasyn_train = adasyn.fit_resample(X_train, y_train)

# Modelleri tanımlama
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(eval_metric='logloss'),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB()
}

# Performans değerlendirme fonksiyonu
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    for model_name, model in models.items():
        # Grid Search ile hiperparametre optimizasyonu
        if model_name == 'Logistic Regression':
            param_grid = {'C': [0.01, 0.1, 1, 10, 100]}
        elif model_name == 'Decision Tree':
            param_grid = {'max_depth': [None, 10, 20, 30, 40, 50]}
        elif model_name == 'Random Forest':
            param_grid = {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20, 30]}
        elif model_name == 'Gradient Boosting':
            param_grid = {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]}
        elif model_name == 'XGBoost':
            param_grid = {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]}
        elif model_name == 'KNN':
            param_grid = {'n_neighbors': [3, 5, 7, 9]}
        elif model_name == 'Naive Bayes':
            param_grid = {}
        else:
            param_grid = {}

        grid_search = GridSearchCV(model, param_grid, cv=3, scoring='accuracy')
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        best_models[model_name] = best_model
        
        y_pred = best_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[model_name] = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'Confusion Matrix': confusion_matrix(y_test, y_pred),
            'ROC AUC': roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1])
        }
        
    return results, best_models

# Performans metriklerini görselleştirme fonksiyonu
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])
    metrics_df.plot(kind='bar', figsize=(14, 8))
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xlabel('Models')
    plt.ylabel('Scores')
    plt.xticks(rotation=45)
    plt.legend(loc='best')
    plt.show()

# Confusion Matrix görselleştirme fonksiyonu
def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(20, 15))
    axes = axes.flatten()
    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')
    plt.tight_layout()
    plt.show()

# ROC Eğrisi görselleştirme fonksiyonu
def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    plt.figure(figsize=(14, 8))
    for model_name, best_model in best_models.items():
        y_proba = best_model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc_score(y_test, y_proba):.4f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} ROC Curves')
    plt.legend(loc='best')
    plt.show()

# Orijinal veri seti ile model değerlendirmesi
print("Evaluating models with original dataset...")
original_results, original_best_models = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')

# SMOTE veri seti ile model değerlendirmesi
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models = evaluate_models(X_smote_train, X_test, y_smote_train, y_smote_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_test, y_smote_test, title_prefix='SMOTE')

# ADASYN veri seti ile model değerlendirmesi
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models = evaluate_models(X_adasyn_train, X_test, y_adasyn_train, y_adasyn_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_test, y_adasyn_test, title_prefix='ADASYN')


# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE, ADASYN
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten
from sklearn.pipeline import Pipeline

# Uyarıları görmezden gel
warnings.filterwarnings('ignore')

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Duplicate removal
data.drop_duplicates(inplace=True)

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Veri dengeleme ve preprocessing
X = data.drop(columns=['cardio'])
y = data['cardio']

# Kategorik verileri sayısal verilere dönüştürme (eğer varsa)
for column in X.columns:
    if X[column].dtype == 'object':
        le = LabelEncoder()
        X[column] = le.fit_transform(X[column])

# Standartlaştırma
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SMOTE ile veri dengeleme
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_scaled, y)

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)

# Model tanımlama ve hyperparametre gridleri
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=500)
}

param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'MLP': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'activation': ['tanh', 'relu'], 'solver': ['adam', 'sgd']}
}

# Performans değerlendirme ve zaman ölçme
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    timing = {}

    for model_name, model in models.items():
        start_time = time.time()
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model
        
        training_time = time.time() - start_time
        timing[model_name] = training_time

        # Çapraz doğrulama
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models, timing

# CNN Modeli
def create_cnn_model(input_shape):
    model = Sequential([
        Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(100, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# LSTM Modeli
def create_lstm_model(input_shape):
    model = Sequential([
        LSTM(50, activation='relu', input_shape=input_shape),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# CNN Eğitimi
input_shape = (X_train.shape[1], 1)
X_train_cnn = np.expand_dims(X_train, axis=2)
X_test_cnn = np.expand_dims(X_test, axis=2)

cnn_model = create_cnn_model(input_shape)
start_time = time.time()
cnn_model.fit(X_train_cnn, y_train, epochs=10, batch_size=32, verbose=0)
cnn_training_time = time.time() - start_time

cnn_y_pred_proba = cnn_model.predict(X_test_cnn).ravel()
cnn_y_pred = (cnn_y_pred_proba > 0.5).astype(int)
cnn_results = {
    'Test Accuracy': accuracy_score(y_test, cnn_y_pred),
    'Precision': precision_score(y_test, cnn_y_pred),
    'Recall': recall_score(y_test, cnn_y_pred),
    'F1 Score': f1_score(y_test, cnn_y_pred),
    'AUC': roc_auc_score(y_test, cnn_y_pred_proba),
    'Confusion Matrix': confusion_matrix(y_test, cnn_y_pred)
}

# LSTM Eğitimi
lstm_model = create_lstm_model(input_shape)
start_time = time.time()
lstm_model.fit(X_train_cnn, y_train, epochs=10, batch_size=32, verbose=0)
lstm_training_time = time.time() - start_time

lstm_y_pred_proba = lstm_model.predict(X_test_cnn).ravel()
lstm_y_pred = (lstm_y_pred_proba > 0.5).astype(int)
lstm_results = {
    'Test Accuracy': accuracy_score(y_test, lstm_y_pred),
    'Precision': precision_score(y_test, lstm_y_pred),
    'Recall': recall_score(y_test, lstm_y_pred),
    'F1 Score': f1_score(y_test, lstm_y_pred),
    'AUC': roc_auc_score(y_test, lstm_y_pred_proba),
    'Confusion Matrix': confusion_matrix(y_test, lstm_y_pred)
}

# Sonuçları görselleştirme
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T
    metrics_df = metrics_df[['CV Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC']]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'{title_prefix} Performance Metrics', fontsize=16)

    for idx, metric in enumerate(metrics_df.columns):
        ax = axes[idx//3, idx%3]
        sns.barplot(x=metrics_df.index, y=metric, data=metrics_df, ax=ax)
        ax.set_title(metric)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    plt.show()

def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(f'{title_prefix} Confusion Matrices', fontsize=16)

    for idx, (model_name, metrics) in enumerate(results.items()):
        ax = axes[idx//5, idx%5]
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax)
        ax.title.set_text(model_name)

    plt.tight_layout()
    plt.show()

def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle(f'{title_prefix} ROC Curves', fontsize=16)

    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        ax.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right')
    plt.show()

# Zaman çizelgesi görselleştirme
def plot_timing_chart(timing, title='Model Training Time'):
    timing_df = pd.DataFrame(list(timing.items()), columns=['Model', 'Time'])
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(x='Model', y='Time', data=timing_df, ax=ax)
    ax.set_title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# Modelleri değerlendirme
results, best_models, timing = evaluate_models(X_train, X_test, y_train, y_test)

# Derin öğrenme sonuçlarını ekleme
results['CNN'] = cnn_results
results['LSTM'] = lstm_results
timing['CNN'] = cnn_training_time
timing['LSTM'] = lstm_training_time

# Performans metriklerini görselleştirme
plot_performance_metrics(results)
plot_confusion_matrices(results)
plot_roc_curves(results, best_models, X_test, y_test)

# Eğitim süresini görselleştirme
plot_timing_chart(timing)


# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE, ADASYN
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten
from sklearn.pipeline import Pipeline

# Uyarıları görmezden gel
warnings.filterwarnings('ignore')

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Duplicate removal
data.drop_duplicates(inplace=True)

# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Veri dengeleme ve preprocessing
X = data.drop(columns=['cardio'])
y = data['cardio']

# Kategorik verileri sayısal verilere dönüştürme (eğer varsa)
for column in X.columns:
    if X[column].dtype == 'object':
        le = LabelEncoder()
        X[column] = le.fit_transform(X[column])

# Standartlaştırma
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SMOTE ile veri dengeleme
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_scaled, y)

# PCA uygulama
pca = PCA(n_components=0.95)  # Varyansın %95'ini koruyan bileşen sayısı
X_pca = pca.fit_transform(X_smote)

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X_pca, y_smote, test_size=0.3, random_state=42)

# Model tanımlama ve hyperparametre gridleri
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=500)
}

param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'MLP': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'activation': ['tanh', 'relu'], 'solver': ['adam', 'sgd']}
}

# Performans değerlendirme ve zaman ölçme
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    timing = {}

    for model_name, model in models.items():
        start_time = time.time()
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model
        
        training_time = time.time() - start_time
        timing[model_name] = training_time

        # Çapraz doğrulama
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models, timing

# CNN Modeli
def create_cnn_model(input_shape):
    model = Sequential([
        Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(100, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# LSTM Modeli
def create_lstm_model(input_shape):
    model = Sequential([
        LSTM(50, activation='relu', input_shape=input_shape),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# CNN Eğitimi
input_shape = (X_train.shape[1], 1)
X_train_cnn = np.expand_dims(X_train, axis=2)
X_test_cnn = np.expand_dims(X_test, axis=2)

cnn_model = create_cnn_model(input_shape)
start_time = time.time()
cnn_model.fit(X_train_cnn, y_train, epochs=10, batch_size=32, verbose=0)
cnn_training_time = time.time() - start_time

cnn_y_pred_proba = cnn_model.predict(X_test_cnn).ravel()
cnn_y_pred = (cnn_y_pred_proba > 0.5).astype(int)
cnn_results = {
    'Test Accuracy': accuracy_score(y_test, cnn_y_pred),
    'Precision': precision_score(y_test, cnn_y_pred),
    'Recall': recall_score(y_test, cnn_y_pred),
    'F1 Score': f1_score(y_test, cnn_y_pred),
    'AUC': roc_auc_score(y_test, cnn_y_pred_proba),
    'Confusion Matrix': confusion_matrix(y_test, cnn_y_pred)
}

# LSTM Eğitimi
lstm_model = create_lstm_model(input_shape)
start_time = time.time()
lstm_model.fit(X_train_cnn, y_train, epochs=10, batch_size=32, verbose=0)
lstm_training_time = time.time() - start_time

lstm_y_pred_proba = lstm_model.predict(X_test_cnn).ravel()
lstm_y_pred = (lstm_y_pred_proba > 0.5).astype(int)
lstm_results = {
    'Test Accuracy': accuracy_score(y_test, lstm_y_pred),
    'Precision': precision_score(y_test, lstm_y_pred),
    'Recall': recall_score(y_test, lstm_y_pred),
    'F1 Score': f1_score(y_test, lstm_y_pred),
    'AUC': roc_auc_score(y_test, lstm_y_pred_proba),
    'Confusion Matrix': confusion_matrix(y_test, lstm_y_pred)
}

# Özellik önem derecelerini hesaplama (RandomForest ve XGBoost için)
feature_importances = {}

def get_feature_importances(model, model_name, feature_names):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        feature_importances[model_name] = [(feature_names[i], importances[i]) for i in indices]

get_feature_importances(best_models['Random Forest'], 'Random Forest', X.columns)
get_feature_importances(best_models['XGBoost'], 'XGBoost', X.columns)

# Sonuçları görselleştirme
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T
    metrics_df = metrics_df[['CV Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC']]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'{title_prefix} Performance Metrics', fontsize=16)

    for idx, metric in enumerate(metrics_df.columns):
        ax = axes[idx//3, idx%3]
        sns.barplot(x=metrics_df.index, y=metric, data=metrics_df, ax=ax)
        ax.set_title(metric)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    plt.show()

def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(f'{title_prefix} Confusion Matrices', fontsize=16)

    for idx, (model_name, metrics) in enumerate(results.items()):
        ax = axes[idx//5, idx%5]
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax)
        ax.title.set_text(model_name)

    plt.tight_layout()
    plt.show()

def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle(f'{title_prefix} ROC Curves', fontsize=16)

    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        ax.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right')
    plt.show()

# Zaman çizelgesi görselleştirme
def plot_timing_chart(timing, title='Model Training Time'):
    timing_df = pd.DataFrame(list(timing.items()), columns=['Model', 'Time'])
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(x='Model', y='Time', data=timing_df, ax=ax)
    ax.set_title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# Özellik önem derecelerini görselleştirme
def plot_feature_importances(feature_importances):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Feature Importances', fontsize=16)

    for idx, (model_name, importances) in enumerate(feature_importances.items()):
        df = pd.DataFrame(importances, columns=['Feature', 'Importance'])
        df = df.sort_values(by='Importance', ascending=False)
        sns.barplot(x='Importance', y='Feature', data=df, ax=axes[idx])
        axes[idx].set_title(model_name)

    plt.tight_layout()
    plt.show()

# Modelleri değerlendirme
results, best_models, timing = evaluate_models(X_train, X_test, y_train, y_test)

# Derin öğrenme sonuçlarını ekleme
results['CNN'] = cnn_results
results['LSTM'] = lstm_results
timing['CNN'] = cnn_training_time
timing['LSTM'] = lstm_training_time

# Performans metriklerini görselleştirme
plot_performance_metrics(results)
plot_confusion_matrices(results)
plot_roc_curves(results, best_models, X_test, y_test)

# Eğitim süresini görselleştirme
plot_timing_chart(timing)

# Özellik önem derecelerini görselleştirme
plot_feature_importances(feature_importances)


# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten

# Uyarıları görmezden gel
warnings.filterwarnings('ignore')

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# 1. Eksik Verilerin İşlenmesi
missing_values = data.isnull().sum()
print("Eksik Veri Sayıları:\n", missing_values)

# Eksik veri varsa ortalama ile doldurma (Bu adım datasetin genel yapısına göre değişebilir)
data.fillna(data.mean(), inplace=True)

# 2. Aykırı Değerlerin Temizlenmesi
# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Diğer sayısal sütunlar için aykırı değerleri temizleme (gerekirse)
numerical_columns = data.select_dtypes(include=[np.number]).columns.tolist()
for col in numerical_columns:
    if col != 'BMI':
        upper_limit = data[col].quantile(0.99)
        lower_limit = data[col].quantile(0.01)
        data[col] = np.where(data[col] > upper_limit, upper_limit, data[col])
        data[col] = np.where(data[col] < lower_limit, lower_limit, data[col])

# 3. Kategorik Verilerin Sayısallaştırılması
categorical_columns = data.select_dtypes(include=[object]).columns.tolist()
for column in categorical_columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])

# 4. Veri Standardizasyonu
scaler = StandardScaler()
numerical_columns = data.select_dtypes(include=[np.number]).columns.tolist()
data[numerical_columns] = scaler.fit_transform(data[numerical_columns])





# ... your code up to data preprocessing ...

# Hedef değişkeni (cardio) kontrol etme ve ikili sınıflandırma etiketi olduğundan emin olma
print(data['cardio'].value_counts())

# 5. Veriyi eğitim ve test setlerine ayırma
X = data.drop(columns=['cardio'])
y = data['cardio']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ... rest of your code for model training, evaluation, and visualization ...







# 6. Veri Dengeleme
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# 7. PCA Uygulama
pca = PCA(n_components=0.95)  # Varyansın %95'ini koruyan bileşen sayısı
X_train_pca = pca.fit_transform(X_train_smote)
X_test_pca = pca.transform(X_test)

# Eğitim ve test veri setlerinin boyutları
print(f'Toplam veri sayısı: {len(data)}')
print(f'Eğitim veri seti boyutu: {len(X_train)}')
print(f'Test veri seti boyutu: {len(X_test)}')

# Model tanımlama ve hyperparametre gridleri
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=500)
}

param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'MLP': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'activation': ['tanh', 'relu'], 'solver': ['adam', 'sgd']}
}

# Performans değerlendirme ve zaman ölçme
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    timing = {}

    for model_name, model in models.items():
        start_time = time.time()
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model
        
        training_time = time.time() - start_time
        timing[model_name] = training_time

        # Çapraz doğrulama
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models, timing

# CNN Modeli
def create_cnn_model(input_shape):
    model = Sequential([
        Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(100, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# LSTM Modeli
def create_lstm_model(input_shape):
    model = Sequential([
        LSTM(50, activation='relu', input_shape=input_shape),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# CNN ve LSTM modelleri için veriyi yeniden şekillendirme
X_train_dl = X_train_pca.reshape((X_train_pca.shape[0], X_train_pca.shape[1], 1))
X_test_dl = X_test_pca.reshape((X_test_pca.shape[0], X_test_pca.shape[1], 1))

# CNN Modeli Eğitimi
cnn_model = create_cnn_model((X_train_dl.shape[1], 1))
cnn_start_time = time.time()
cnn_model.fit(X_train_dl, y_train_smote, epochs=10, batch_size=32, verbose=2)
cnn_training_time = time.time() - cnn_start_time
cnn_y_pred = (cnn_model.predict(X_test_dl) > 0.5).astype("int32")
cnn_y_pred_proba = cnn_model.predict(X_test_dl)
cnn_results = {
    'CV Accuracy': np.nan,  # CNN için CV uygulanmadı
    'Test Accuracy': accuracy_score(y_test, cnn_y_pred),
    'Precision': precision_score(y_test, cnn_y_pred),
    'Recall': recall_score(y_test, cnn_y_pred),
    'F1 Score': f1_score(y_test, cnn_y_pred),
    'AUC': roc_auc_score(y_test, cnn_y_pred_proba),
    'Confusion Matrix': confusion_matrix(y_test, cnn_y_pred)
}

# LSTM Modeli Eğitimi
lstm_model = create_lstm_model((X_train_dl.shape[1], 1))
lstm_start_time = time.time()
lstm_model.fit(X_train_dl, y_train_smote, epochs=10, batch_size=32, verbose=2)
lstm_training_time = time.time() - lstm_start_time
lstm_y_pred = (lstm_model.predict(X_test_dl) > 0.5).astype("int32")
lstm_y_pred_proba = lstm_model.predict(X_test_dl)
lstm_results = {
    'CV Accuracy': np.nan,  # LSTM için CV uygulanmadı
    'Test Accuracy': accuracy_score(y_test, lstm_y_pred),
    'Precision': precision_score(y_test, lstm_y_pred),
    'Recall': recall_score(y_test, lstm_y_pred),
    'F1 Score': f1_score(y_test, lstm_y_pred),
    'AUC': roc_auc_score(y_test, lstm_y_pred_proba),
    'Confusion Matrix': confusion_matrix(y_test, lstm_y_pred)
}

# Özellik önem derecelerini hesaplama (RandomForest ve XGBoost için)
feature_importances = {}

def get_feature_importances(model, model_name, feature_names):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        feature_importances[model_name] = [(feature_names[i], importances[i]) for i in indices]

get_feature_importances(best_models['Random Forest'], 'Random Forest', X.columns)
get_feature_importances(best_models['XGBoost'], 'XGBoost', X.columns)

# Sonuçları görselleştirme
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T
    metrics_df = metrics_df[['CV Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC']]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'{title_prefix} Performance Metrics', fontsize=16)

    for idx, metric in enumerate(metrics_df.columns):
        ax = axes[idx//3, idx%3]
        sns.barplot(x=metrics_df.index, y=metric, data=metrics_df, ax=ax)
        ax.set_title(metric)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    plt.show()

def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(f'{title_prefix} Confusion Matrices', fontsize=16)

    for idx, (model_name, metrics) in enumerate(results.items()):
        ax = axes[idx//5, idx%5]
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax)
        ax.title.set_text(model_name)

    plt.tight_layout()
    plt.show()

def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle(f'{title_prefix} ROC Curves', fontsize=16)

    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        ax.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right')
    plt.show()

# Zaman çizelgesi görselleştirme
def plot_timing_chart(timing, title='Model Training Time'):
    timing_df = pd.DataFrame(list(timing.items()), columns=['Model', 'Time'])
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(x='Model', y='Time', data=timing_df, ax=ax)
    ax.set_title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# Özellik önem derecelerini görselleştirme
def plot_feature_importances(feature_importances):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Feature Importances', fontsize=16)

    for idx, (model_name, importances) in enumerate(feature_importances.items()):
        df = pd.DataFrame(importances, columns=['Feature', 'Importance'])
        df = df.sort_values(by='Importance', ascending=False)
        sns.barplot(x='Importance', y='Feature', data=df, ax=axes[idx])
        axes[idx].set_title(model_name)

    plt.tight_layout()
    plt.show()

# Modelleri değerlendirme
results, best_models, timing = evaluate_models(X_train_pca, X_test_pca, y_train_smote, y_test)

# Derin öğrenme sonuçlarını ekleme
results['CNN'] = cnn_results
results['LSTM'] = lstm_results
timing['CNN'] = cnn_training_time
timing['LSTM'] = lstm_training_time

# Performans metriklerini görselleştirme
plot_performance_metrics(results)
plot_confusion_matrices(results)
plot_roc_curves(results, best_models, X_test_pca, y_test)

# Eğitim süresini görselleştirme
plot_timing_chart(timing)

# Özellik önem derecelerini görselleştirme
plot_feature_importances(feature_importances)


# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten

# Uyarıları görmezden gel
warnings.filterwarnings('ignore')

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Eksik Veri Analizi
missing_values = data.isnull().sum()
print("Eksik Veri Sayıları:\n", missing_values)

# Eksik veri varsa ortalama ile doldurma
data.fillna(data.mean(), inplace=True)


# In[3]:


# BMI sütunundaki aykırı değerleri temizleme
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Diğer sayısal sütunlar için aykırı değerleri temizleme (gerekirse)
numerical_columns = data.select_dtypes(include=[np.number]).columns.tolist()
for col in numerical_columns:
    if col != 'BMI':
        upper_limit = data[col].quantile(0.99)
        lower_limit = data[col].quantile(0.01)
        data[col] = np.where(data[col] > upper_limit, upper_limit, data[col])
        data[col] = np.where(data[col] < lower_limit, lower_limit, data[col])


# In[4]:


categorical_columns = data.select_dtypes(include=[object]).columns.tolist()
for column in categorical_columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])


# In[5]:


scaler = StandardScaler()
numerical_columns = data.select_dtypes(include=[np.number]).columns.tolist()
data[numerical_columns] = scaler.fit_transform(data[numerical_columns])


# In[6]:


# Hedef değişkeni kontrol etme ve ikili sınıflandırma etiketi olduğundan emin olma
print(data['cardio'].value_counts())

X = data.drop(columns=['cardio'])
y = data['cardio']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Eğitim ve test veri setlerinin boyutları
print(f'Toplam veri sayısı: {len(data)}')
print(f'Eğitim veri seti boyutu: {len(X_train)}')
print(f'Test veri seti boyutu: {len(X_test)}')


# In[9]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import warnings

# Uyarıları görmezden gel
warnings.filterwarnings('ignore')

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Eksik veri varsa ortalama ile doldurma
data.fillna(data.mean(), inplace=True)

# Aykırı değerleri temizleme
numerical_columns = data.select_dtypes(include=[np.number]).columns.tolist()
for col in numerical_columns:
    upper_limit = data[col].quantile(0.99)
    lower_limit = data[col].quantile(0.01)
    data[col] = np.where(data[col] > upper_limit, upper_limit, data[col])
    data[col] = np.where(data[col] < lower_limit, lower_limit, data[col])

# Kategorik verilerin sayısallaştırılması
categorical_columns = data.select_dtypes(include=[object]).columns.tolist()
for column in categorical_columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])

# Veri setini standardize etme
scaler = StandardScaler()
numerical_columns = data.select_dtypes(include=[np.number]).columns.tolist()
data[numerical_columns] = scaler.fit_transform(data[numerical_columns])

# Hedef değişkenini kontrol etme ve ikili sınıflandırma etiketi olduğundan emin olma
print(data['cardio'].value_counts())
print(data['cardio'].dtypes)

# Hedef değişkenini ikili sınıflandırma etiketi haline getirme
threshold = data['cardio'].mean()
data['cardio_binary'] = (data['cardio'] > threshold).astype(int)

# Yeni hedef değişkeni ile veriyi ayırma
X = data.drop(columns=['cardio', 'cardio_binary'])
y = data['cardio_binary']

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# SMOTE ile veri dengeleme
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"SMOTE sonrası eğitim veri seti boyutu: {X_train_smote.shape}")
print(f"SMOTE sonrası eğitim etiket seti boyutu: {y_train_smote.shape}")


# In[10]:


# PCA uygulama
pca = PCA(n_components=0.95)  # Varyansın %95'ini koruyan bileşen sayısı
X_train_pca = pca.fit_transform(X_train_smote)
X_test_pca = pca.transform(X_test)


# In[11]:


# Model tanımlama ve hyperparametre gridleri
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=500)
}

param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'MLP': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'activation': ['tanh', 'relu'], 'solver': ['adam', 'sgd']}
}

# Performans değerlendirme ve zaman ölçme
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    timing = {}

    for model_name, model in models.items():
        start_time = time.time()
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model
        
        training_time = time.time() - start_time
        timing[model_name] = training_time

        # Çapraz doğrulama
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models, timing

# Modelleri değerlendirme
results, best_models, timing = evaluate_models(X_train_pca, X_test_pca, y_train_smote, y_test)


# In[12]:


# CNN Modeli
def create_cnn_model(input_shape):
    model = Sequential([
        Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(100, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# LSTM Modeli
def create_lstm_model(input_shape):
    model = Sequential([
        LSTM(50, activation='relu', input_shape=input_shape),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# CNN ve LSTM modelleri için veriyi yeniden şekillendirme
X_train_dl = X_train_pca.reshape((X_train_pca.shape[0], X_train_pca.shape[1], 1))
X_test_dl = X_test_pca.reshape((X_test_pca.shape[0], X_test_pca.shape[1], 1))

# CNN Modeli Eğitimi
cnn_model = create_cnn_model((X_train_dl.shape[1], 1))
cnn_start_time = time.time()
cnn_model.fit(X_train_dl, y_train_smote, epochs=10, batch_size=32, verbose=2)
cnn_training_time = time.time() - cnn_start_time
cnn_y_pred = (cnn_model.predict(X_test_dl) > 0.5).astype("int32")
cnn_y_pred_proba = cnn_model.predict(X_test_dl)
cnn_results = {
    'CV Accuracy': np.nan,  # CNN için CV uygulanmadı
    'Test Accuracy': accuracy_score(y_test, cnn_y_pred),
    'Precision': precision_score(y_test, cnn_y_pred),
    'Recall': recall_score(y_test, cnn_y_pred),
    'F1 Score': f1_score(y_test, cnn_y_pred),
    'AUC': roc_auc_score(y_test, cnn_y_pred_proba),
    'Confusion Matrix': confusion_matrix(y_test, cnn_y_pred)
}

# LSTM Modeli Eğitimi
lstm_model = create_lstm_model((X_train_dl.shape[1], 1))
lstm_start_time = time.time()
lstm_model.fit(X_train_dl, y_train_smote, epochs=10, batch_size=32, verbose=2)
lstm_training_time = time.time() - lstm_start_time
lstm_y_pred = (lstm_model.predict(X_test_dl) > 0.5).astype("int32")
lstm_y_pred_proba = lstm_model.predict(X_test_dl)
lstm_results = {
    'CV Accuracy': np.nan,  # LSTM için CV uygulanmadı
    'Test Accuracy': accuracy_score(y_test, lstm_y_pred),
    'Precision': precision_score(y_test, lstm_y_pred),
    'Recall': recall_score(y_test, lstm_y_pred),
    'F1 Score': f1_score(y_test, lstm_y_pred),
    'AUC': roc_auc_score(y_test, lstm_y_pred_proba),
    'Confusion Matrix': confusion_matrix(y_test, lstm_y_pred)
}


# In[13]:


# Özellik önem derecelerini hesaplama (RandomForest ve XGBoost için)
feature_importances = {}

def get_feature_importances(model, model_name, feature_names):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        feature_importances[model_name] = [(feature_names[i], importances[i]) for i in indices]

get_feature_importances(best_models['Random Forest'], 'Random Forest', X.columns)
get_feature_importances(best_models['XGBoost'], 'XGBoost', X.columns)

# Sonuçları görselleştirme
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T
    metrics_df = metrics_df[['CV Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC']]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'{title_prefix} Performance Metrics', fontsize=16)

    for idx, metric in enumerate(metrics_df.columns):
        ax = axes[idx//3, idx%3]
        sns.barplot(x=metrics_df.index, y=metric, data=metrics_df, ax=ax)
        ax.set_title(metric)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    plt.show()

def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(f'{title_prefix} Confusion Matrices', fontsize=16)

    for idx, (model_name, metrics) in enumerate(results.items()):
        ax = axes[idx//5, idx%5]
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax)
        ax.title.set_text(model_name)

    plt.tight_layout()
    plt.show()

def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle(f'{title_prefix} ROC Curves', fontsize=16)

    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        ax.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right')
    plt.show()

# Zaman çizelgesi görselleştirme
def plot_timing_chart(timing, title='Model Training Time'):
    timing_df = pd.DataFrame(list(timing.items()), columns=['Model', 'Time'])
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(x='Model', y='Time', data=timing_df, ax=ax)
    ax.set_title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# Özellik önem derecelerini görselleştirme
def plot_feature_importances(feature_importances):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Feature Importances', fontsize=16)

    for idx, (model_name, importances) in enumerate(feature_importances.items()):
        df = pd.DataFrame(importances, columns=['Feature', 'Importance'])
        df = df.sort_values(by='Importance', ascending=False)
        sns.barplot(x='Importance', y='Feature', data=df, ax=axes[idx])
        axes[idx].set_title(model_name)

    plt.tight_layout()
    plt.show()

# Derin öğrenme sonuçlarını ekleme
results['CNN'] = cnn_results
results['LSTM'] = lstm_results
timing['CNN'] = cnn_training_time
timing['LSTM'] = lstm_training_time

# Performans metriklerini görselleştirme
plot_performance_metrics(results)
plot_confusion_matrices(results)
plot_roc_curves(results, best_models, X_test_pca, y_test)

# Eğitim süresini görselleştirme
plot_timing_chart(timing)

# Özellik önem derecelerini görselleştirme
plot_feature_importances(feature_importances)


# In[14]:


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Uyarıları görmezden gel
warnings.filterwarnings('ignore')

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Eksik veri varsa ortalama ile doldurma
data.fillna(data.mean(), inplace=True)

# Aykırı değerleri temizleme
numerical_columns = data.select_dtypes(include=[np.number]).columns.tolist()
for col in numerical_columns:
    upper_limit = data[col].quantile(0.99)
    lower_limit = data[col].quantile(0.01)
    data[col] = np.where(data[col] > upper_limit, upper_limit, data[col])
    data[col] = np.where(data[col] < lower_limit, lower_limit, data[col])

# Kategorik verilerin sayısallaştırılması
categorical_columns = data.select_dtypes(include=[object]).columns.tolist()
for column in categorical_columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])

# Veri setini standardize etme
scaler = StandardScaler()
numerical_columns = data.select_dtypes(include=[np.number]).columns.tolist()
data[numerical_columns] = scaler.fit_transform(data[numerical_columns])

# Hedef değişkenini kontrol etme ve ikili sınıflandırma etiketi olduğundan emin olma
print(data['cardio'].value_counts())
print(data['cardio'].dtypes)

# Hedef değişkenini ikili sınıflandırma etiketi haline getirme
threshold = data['cardio'].mean()
data['cardio_binary'] = (data['cardio'] > threshold).astype(int)

# Yeni hedef değişkeni ile veriyi ayırma
X = data.drop(columns=['cardio', 'cardio_binary'])
y = data['cardio_binary']

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Modellerin tanımlanması
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=500)
}

# Modellerin eğitilmesi ve özellik önem derecelerinin hesaplanması
feature_importances = {}

for model_name, model in models.items():
    model.fit(X_train, y_train)
    result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
    importances = result.importances_mean
    indices = np.argsort(importances)[::-1]
    feature_importances[model_name] = [(X.columns[i], importances[i]) for i in indices]

# Özellik önem derecelerini görselleştirme
def plot_feature_importances(feature_importances):
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Feature Importances', fontsize=16)

    for idx, (model_name, importances) in enumerate(feature_importances.items()):
        df = pd.DataFrame(importances, columns=['Feature', 'Importance'])
        df = df.sort_values(by='Importance', ascending=False)
        sns.barplot(x='Importance', y='Feature', data=df, ax=axes[idx//3, idx%3])
        axes[idx//3, idx%3].set_title(model_name)

    plt.tight_layout()
    plt.show()

plot_feature_importances(feature_importances)


# In[15]:


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Uyarıları görmezden gel
warnings.filterwarnings('ignore')

# Veri setini yükle
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Eksik veri varsa ortalama ile doldurma
data.fillna(data.mean(), inplace=True)

# Aykırı değerleri temizleme
numerical_columns = data.select_dtypes(include=[np.number]).columns.tolist()
for col in numerical_columns:
    upper_limit = data[col].quantile(0.99)
    lower_limit = data[col].quantile(0.01)
    data[col] = np.where(data[col] > upper_limit, upper_limit, data[col])
    data[col] = np.where(data[col] < lower_limit, lower_limit, data[col])

# Kategorik verilerin sayısallaştırılması
categorical_columns = data.select_dtypes(include=[object]).columns.tolist()
for column in categorical_columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])

# Veri setini standardize etme
scaler = StandardScaler()
numerical_columns = data.select_dtypes(include=[np.number]).columns.tolist()
data[numerical_columns] = scaler.fit_transform(data[numerical_columns])

# Hedef değişkenini kontrol etme ve ikili sınıflandırma etiketi olduğundan emin olma
print(data['cardio'].value_counts())
print(data['cardio'].dtypes)

# Hedef değişkenini ikili sınıflandırma etiketi haline getirme
threshold = data['cardio'].mean()
data['cardio_binary'] = (data['cardio'] > threshold).astype(int)

# Yeni hedef değişkeni ile veriyi ayırma
X = data.drop(columns=['cardio', 'cardio_binary'])
y = data['cardio_binary']

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Modellerin tanımlanması
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=500)
}

# Ensemble Modeller
ensemble_models = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('lr', LogisticRegression(max_iter=1000)),
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('lr', LogisticRegression(max_iter=1000)),
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Hybrid Modeller
hybrid_models = {
    'Hybrid 1': VotingClassifier(estimators=[
        ('ensemble', ensemble_models['Voting Classifier']),
        ('gb', GradientBoostingClassifier())
    ], voting='soft'),
    'Hybrid 2': StackingClassifier(estimators=[
        ('ensemble', ensemble_models['Voting Classifier']),
        ('mlp', MLPClassifier(max_iter=500))
    ], final_estimator=RandomForestClassifier())
}

# Tüm modelleri birleştirme
all_models = {**models, **ensemble_models, **hybrid_models}

# Modellerin eğitilmesi ve performanslarının hesaplanması
performance_results = {}

for model_name, model in all_models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred)
    performance_results[model_name] = {
        'Accuracy': accuracy,
        'F1 Score': f1,
        'ROC AUC': roc_auc
    }

# Performans sonuçlarını görselleştirme
performance_df = pd.DataFrame(performance_results).T
performance_df.plot(kind='bar', figsize=(15, 7))
plt.title('Model Performance Comparison')
plt.ylabel('Score')
plt.xticks(rotation=45)
plt.show()

# Özellik önem derecelerinin hesaplanması
feature_importances = {}

for model_name, model in all_models.items():
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
        importances = result.importances_mean
    indices = np.argsort(importances)[::-1]
    feature_importances[model_name] = [(X.columns[i], importances[i]) for i in indices]

# Özellik önem derecelerini görselleştirme
def plot_feature_importances(feature_importances):
    fig, axes = plt.subplots(5, 3, figsize=(20, 25))
    fig.suptitle('Feature Importances', fontsize=16)

    for idx, (model_name, importances) in enumerate(feature_importances.items()):
        df = pd.DataFrame(importances, columns=['Feature', 'Importance'])
        df = df.sort_values(by='Importance', ascending=False)
        sns.barplot(x='Importance', y='Feature', data=df, ax=axes[idx//3, idx%3])
        axes[idx//3, idx%3].set_title(model_name)

    plt.tight_layout()
    plt.show()

plot_feature_importances(feature_importances)


# In[16]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt
from sklearn.exceptions import UndefinedMetricWarning
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Show summary of cleaned data
print(data.describe())

# Balance data (SMOTE, ADASYN, and original)
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_scaled, y)

# ADASYN
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X_scaled, y)

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_smote_train, X_smote_test, y_smote_train, y_smote_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)
X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test = train_test_split(X_adasyn, y_adasyn, test_size=0.3, random_state=42)

# Define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB()
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
}

# Evaluation function
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    
    for model_name, model in models.items():
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        # Cross-validation
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models

# Performance metrics plotting
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

    fig, ax = plt.subplots(figsize=(15, 10))
    metrics_df.drop(columns=['CV Accuracy']).plot(kind='bar', ax=ax)
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xlabel('Models')
    plt.ylabel('Scores')
    plt.xticks(rotation=45)
    plt.legend(loc='best')
    plt.show()

# Confusion matrices plotting
def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(15, 15))
    axes = axes.flatten()

    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')

    plt.tight_layout()
    plt.show()

# ROC curves plotting
def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.show()

# Original dataset evaluation
print("Evaluating models with original dataset...")
original_results, original_best_models = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')

# SMOTE dataset evaluation
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models = evaluate_models(X_smote_train, X_smote_test, y_smote_train, y_smote_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_smote_test, y_smote_test, title_prefix='SMOTE')

# ADASYN dataset evaluation
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models = evaluate_models(X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_adasyn_test, y_adasyn_test, title_prefix='ADASYN')


# In[17]:


from sklearn.ensemble import VotingClassifier
from sklearn.neural_network import MLPClassifier

# Adding new models
models.update({
    'Voting Classifier': VotingClassifier(estimators=list(models.items()), voting='soft'),
    'Random Forest + XGBoost': [
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier())
    ],
    'MLP Classifier': MLPClassifier(max_iter=1000)
})

# Update hyperparameter grids for new models if needed
param_grids.update({
    'MLP Classifier': {'hidden_layer_sizes': [(50,), (100,), (50, 50)]}
})


# In[18]:


def plot_class_distribution(y_original, y_resampled, method_name):
    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(14, 6))

    # Original distribution
    sns.countplot(y_original, ax=ax1)
    ax1.set_title('Class Distribution (Original)')
    ax1.set_xlabel('Cardio')
    ax1.set_ylabel('Count')

    # Resampled distribution
    sns.countplot(y_resampled, ax=ax2)
    ax2.set_title(f'Class Distribution ({method_name} Resampled)')
    ax2.set_xlabel('Cardio')
    ax2.set_ylabel('Count')

    plt.tight_layout()
    plt.show()

# Plotting class distributions
plot_class_distribution(y, y_smote, 'SMOTE')
plot_class_distribution(y, y_adasyn, 'ADASYN')


# In[19]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.exceptions import UndefinedMetricWarning
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Show summary of cleaned data
print(data.describe())

# Balance data (SMOTE, ADASYN, and original)
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_scaled, y)

# ADASYN
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X_scaled, y)

# Function to plot class distribution
def plot_class_distribution(y_original, y_resampled, method_name):
    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(14, 6))

    # Original distribution
    sns.countplot(y_original, ax=ax1)
    ax1.set_title('Class Distribution (Original)')
    ax1.set_xlabel('Cardio')
    ax1.set_ylabel('Count')

    # Resampled distribution
    sns.countplot(y_resampled, ax=ax2)
    ax2.set_title(f'Class Distribution ({method_name} Resampled)')
    ax2.set_xlabel('Cardio')
    ax2.set_ylabel('Count')

    plt.tight_layout()
    plt.show()

# Plotting class distributions
plot_class_distribution(y, y_smote, 'SMOTE')
plot_class_distribution(y, y_adasyn, 'ADASYN')

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_smote_train, X_smote_test, y_smote_train, y_smote_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)
X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test = train_test_split(X_adasyn, y_adasyn, test_size=0.3, random_state=42)

# Define models including new models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'Voting Classifier': VotingClassifier(estimators=list(models.items()), voting='soft'),
    'Random Forest + XGBoost': [
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier())
    ],
    'MLP Classifier': MLPClassifier(max_iter=1000)
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'MLP Classifier': {'hidden_layer_sizes': [(50,), (100,), (50, 50)]}
}

# Evaluation function
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    
    for model_name, model in models.items():
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        elif isinstance(model, list):  # For ensemble models
            ensemble_model = VotingClassifier(estimators=model, voting='soft')
            ensemble_model.fit(X_train, y_train)
            best_models[model_name] = ensemble_model
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        # Cross-validation
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models

# Performance metrics plotting
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

    fig, ax = plt.subplots(figsize=(15, 10))
    metrics_df.drop(columns=['CV Accuracy']).plot(kind='bar', ax=ax)
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xlabel('Models')
    plt.ylabel('Scores')
    plt.xticks(rotation=45)
    plt.legend(loc='best')
    plt.show()

# Confusion matrices plotting
def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(20, 15))
    axes = axes.flatten()

    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')

    plt.tight_layout()
    plt.show()

# ROC curves plotting
def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.show()

# Original dataset evaluation
print("Evaluating models with original dataset...")
original_results, original_best_models = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')

# SMOTE dataset evaluation
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models = evaluate_models(X_smote_train, X_smote_test, y_smote_train, y_smote_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_smote_test, y_smote_test, title_prefix='SMOTE')

# ADASYN dataset evaluation
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models = evaluate_models(X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_adasyn_test, y_adasyn_test, title_prefix='ADASYN')


# In[21]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, BaggingClassifier, StackingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.exceptions import UndefinedMetricWarning
import warnings
import time

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Identify categorical and numerical columns
categorical_cols = data.select_dtypes(include=['object']).columns
numerical_cols = data.select_dtypes(include=['number']).columns.drop('cardio')

# Data Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

# Standardize numerical features and encode categorical features
X = data.drop(columns=['cardio'])
y = data['cardio']

X_preprocessed = preprocessor.fit_transform(X)

# SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_preprocessed, y)

# ADASYN
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X_preprocessed, y)

# Function to plot class distribution
def plot_class_distribution(y_original, y_resampled, method_name):
    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(14, 6))

    # Original distribution
    sns.countplot(x=y_original, ax=ax1)
    ax1.set_title('Class Distribution (Original)')
    ax1.set_xlabel('Cardio')
    ax1.set_ylabel('Count')

    # Resampled distribution
    sns.countplot(x=y_resampled, ax=ax2)
    ax2.set_title(f'Class Distribution ({method_name} Resampled)')
    ax2.set_xlabel('Cardio')
    ax2.set_ylabel('Count')

    plt.tight_layout()
    plt.show()

# Plotting class distributions
plot_class_distribution(y, y_smote, 'SMOTE')
plot_class_distribution(y, y_adasyn, 'ADASYN')

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_preprocessed, y, test_size=0.3, random_state=42)
X_smote_train, X_smote_test, y_smote_train, y_smote_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)
X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test = train_test_split(X_adasyn, y_adasyn, test_size=0.3, random_state=42)

# Define models including new models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'Voting Classifier': VotingClassifier(estimators=[('lr', LogisticRegression(max_iter=1000)),
                                                      ('rf', RandomForestClassifier()),
                                                      ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss')),
                                                      ('knn', KNeighborsClassifier()),
                                                      ('nb', GaussianNB())],
                                           voting='soft'),
    'Bagging Classifier': BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=10, random_state=42),
    'Random Forest + XGBoost': [
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss'))
    ],
    'MLP Classifier': MLPClassifier(max_iter=1000),
    'Deep NN': MLPClassifier(hidden_layer_sizes=(100, 50, 25), max_iter=1000),
    'Stacking Classifier': StackingClassifier(
        estimators=[('rf', RandomForestClassifier()),
                    ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss')),
                    ('mlp', MLPClassifier(max_iter=1000))],
        final_estimator=LogisticRegression(max_iter=1000)
    )
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'MLP Classifier': {'hidden_layer_sizes': [(50,), (100,), (50, 50)]},
    'Deep NN': {'hidden_layer_sizes': [(100, 50, 25), (150, 100, 50), (50, 25, 12)]}
}

# Evaluation function with time measurement
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    time_costs = {}

    for model_name, model in models.items():
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        elif isinstance(model, list):  # For hybrid model
            ensemble_model = VotingClassifier(estimators=model, voting='soft')
            ensemble_model.fit(X_train, y_train)
            best_models[model_name] = ensemble_model
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        elapsed_time = time.time() - start_time
        time_costs[model_name] = elapsed_time

        # Cross-validation
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])

        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }

    return results, best_models, time_costs

def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

    fig, ax = plt.subplots(figsize=(15, 10))
    metrics_df.drop(columns=['CV Accuracy']).plot(kind='bar', ax=ax)
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xlabel('Models')
    plt.ylabel('Scores')
    plt.xticks(rotation=45)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.show()

def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(18, 18))
    axes = axes.flatten()

    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')

    plt.tight_layout()
    plt.show()

def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()

# Model evaluation with original dataset
print("Evaluating models with original dataset...")
original_results, original_best_models, original_time_costs = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')

# Model evaluation with SMOTE dataset
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models, smote_time_costs = evaluate_models(X_smote_train, X_smote_test, y_smote_train, y_smote_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_smote_test, y_smote_test, title_prefix='SMOTE')

# Model evaluation with ADASYN dataset
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models, adasyn_time_costs = evaluate_models(X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_adasyn_test, y_adasyn_test, title_prefix='ADASYN')

# Plotting model time costs
time_costs_df = pd.DataFrame({
    'Original Dataset': original_time_costs,
    'SMOTE Dataset': smote_time_costs,
    'ADASYN Dataset': adasyn_time_costs
})

fig, ax = plt.subplots(figsize=(12, 6))
time_costs_df.plot(kind='bar', ax=ax)
plt.title('Model Training Time Costs')
plt.xlabel('Models')
plt.ylabel('Time (seconds)')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.tight_layout()
plt.show()


# In[25]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import seaborn as sns
import matplotlib.pyplot as plt
import time
from imblearn.over_sampling import SMOTE

# Load the dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Display the first few rows to understand the structure
print(data.head())
print(data.columns)

# Identify the target column 'cardio'
target_column_name = 'cardio'

# Step 1: Data Preprocessing

# Handle missing values
imputer = SimpleImputer(strategy='mean')
data.iloc[:, :] = imputer.fit_transform(data)

# Handle duplicate rows
data.drop_duplicates(inplace=True)

# Identify and handle outliers (using z-score method)
from scipy import stats
z_scores = np.abs(stats.zscore(data.select_dtypes(include=np.number)))
data = data[(z_scores < 3).all(axis=1)]

# Addressing imbalanced data (using SMOTE)
X = data.drop(target_column_name, axis=1)
y = data[target_column_name]

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# Step 2: Applying Machine Learning Models

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVC": SVC(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}

# Ensemble models
voting_clf = VotingClassifier(estimators=[
    ('lr', LogisticRegression(max_iter=1000)), 
    ('rf', RandomForestClassifier()), 
    ('svc', SVC(probability=True))
], voting='soft')

stacking_clf = StackingClassifier(
    estimators=[
        ('lr', LogisticRegression(max_iter=1000)),
        ('dt', DecisionTreeClassifier()),
        ('svc', SVC(probability=True))
    ],
    final_estimator=RandomForestClassifier()
)

# Hybrid models
hybrid_model_1 = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', voting_clf)
])

hybrid_model_2 = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', stacking_clf)
])

all_models = {**models, "Voting Classifier": voting_clf, "Stacking Classifier": stacking_clf, "Hybrid Model 1": hybrid_model_1, "Hybrid Model 2": hybrid_model_2}

# Step 3: Evaluate Models
results = {}
timing = {}

for name, model in all_models.items():
    start_time = time.time()
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    end_time = time.time()
    timing[name] = end_time - start_time
    results[name] = cv_scores

# Step 4: Illustrating Results

# Performance metrics
performance_df = pd.DataFrame(results).T
performance_df.columns = [f'Fold {i+1}' for i in range(performance_df.shape[1])]
performance_df['Mean Accuracy'] = performance_df.mean(axis=1)
performance_df['Std Accuracy'] = performance_df.std(axis=1)
performance_df['Training Time (s)'] = pd.Series(timing)

# Visualizing Results
plt.figure(figsize=(14, 7))
sns.barplot(x=performance_df.index, y=performance_df['Mean Accuracy'], palette='viridis')
plt.title('Model Performance Comparison')
plt.xlabel('Model')
plt.ylabel('Mean Accuracy')
plt.xticks(rotation=45)
plt.show()

# Detailed explanation and summary
performance_df.sort_values(by='Mean Accuracy', ascending=False, inplace=True)
print("Detailed Performance Metrics:\n", performance_df)

# Display the class distribution before and after SMOTE
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
sns.countplot(x=y, ax=ax[0], palette='viridis')
ax[0].set_title('Class Distribution Before SMOTE')
sns.countplot(x=y_res, ax=ax[1], palette='viridis')
ax[1].set_title('Class Distribution After SMOTE')
plt.show()


# In[26]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
import seaborn as sns
import matplotlib.pyplot as plt
import time
from imblearn.over_sampling import SMOTE

# Load the dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Display the first few rows to understand the structure
print(data.head())
print(data.columns)

# Identify the target column 'cardio'
target_column_name = 'cardio'

# Step 1: Data Preprocessing

# Handle missing values
imputer = SimpleImputer(strategy='mean')
data.iloc[:, :] = imputer.fit_transform(data)

# Handle duplicate rows
data.drop_duplicates(inplace=True)

# Identify and handle outliers (using z-score method)
from scipy import stats
z_scores = np.abs(stats.zscore(data.select_dtypes(include=np.number)))
data = data[(z_scores < 3).all(axis=1)]

# Addressing imbalanced data (using SMOTE)
X = data.drop(target_column_name, axis=1)
y = data[target_column_name]

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# Step 2: Applying Machine Learning Models

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
    "AdaBoost": AdaBoostClassifier(),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

# Ensemble models
voting_clf = VotingClassifier(estimators=[
    ('lr', LogisticRegression(max_iter=1000)), 
    ('rf', RandomForestClassifier()), 
    ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss'))
], voting='soft')

stacking_clf = StackingClassifier(
    estimators=[
        ('lr', LogisticRegression(max_iter=1000)),
        ('dt', DecisionTreeClassifier()),
        ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss'))
    ],
    final_estimator=RandomForestClassifier()
)

# Hybrid models
hybrid_model_1 = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', voting_clf)
])

hybrid_model_2 = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', stacking_clf)
])

all_models = {**models, "Voting Classifier": voting_clf, "Stacking Classifier": stacking_clf, "Hybrid Model 1": hybrid_model_1, "Hybrid Model 2": hybrid_model_2}

# Step 3: Evaluate Models
results = {}
timing = {}
roc_auc_scores = {}

for name, model in all_models.items():
    start_time = time.time()
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    end_time = time.time()
    timing[name] = end_time - start_time
    results[name] = cv_scores
    
    # Train model to get ROC AUC score
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
    roc_auc_scores[name] = roc_auc_score(y_test, y_proba)

# Step 4: Illustrating Results

# Performance metrics
performance_df = pd.DataFrame(results).T
performance_df.columns = [f'Fold {i+1}' for i in range(performance_df.shape[1])]
performance_df['Mean Accuracy'] = performance_df.mean(axis=1)
performance_df['Std Accuracy'] = performance_df.std(axis=1)
performance_df['Training Time (s)'] = pd.Series(timing)
performance_df['ROC AUC Score'] = pd.Series(roc_auc_scores)

# Visualizing Results
plt.figure(figsize=(14, 7))
sns.barplot(x=performance_df.index, y=performance_df['Mean Accuracy'], palette='viridis')
plt.title('Model Performance Comparison')
plt.xlabel('Model')
plt.ylabel('Mean Accuracy')
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(14, 7))
sns.barplot(x=performance_df.index, y=performance_df['ROC AUC Score'], palette='viridis')
plt.title('Model ROC AUC Score Comparison')
plt.xlabel('Model')
plt.ylabel('ROC AUC Score')
plt.xticks(rotation=45)
plt.show()

# Detailed explanation and summary
performance_df.sort_values(by='Mean Accuracy', ascending=False, inplace=True)
print("Detailed Performance Metrics:\n", performance_df)

# Display the class distribution before and after SMOTE
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
sns.countplot(x=y, ax=ax[0], palette='viridis')
ax[0].set_title('Class Distribution Before SMOTE')
sns.countplot(x=y_res, ax=ax[1], palette='viridis')
ax[1].set_title('Class Distribution After SMOTE')
plt.show()

# Plot ROC curves for the best models
plt.figure(figsize=(14, 7))
for name, model in all_models.items():
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc_scores[name]:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curves')
plt.legend(loc='lower right')
plt.show()

# Plot correlation matrix
corr_matrix = data.corr()
plt.figure(figsize=(14, 12))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# Confusion matrix for the best model
best_model_name = performance_df.index[0]
best_model = all_models[best_model_name]
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title(f'Confusion Matrix for {best_model_name}')
plt.show()


# In[27]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import time
from imblearn.over_sampling import SMOTE
from scipy import stats

# Load the dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k.csv')

# Display the first few rows to understand the structure
print("First few rows of the dataset:")
print(data.head())
print("Dataset columns:")
print(data.columns)

# Identify the target column 'cardio'
target_column_name = 'cardio'

# Step 1: Data Preprocessing

# Initial data information
print("\nInitial data information:")
print(data.info())

# Handle missing values
imputer = SimpleImputer(strategy='mean')
data.iloc[:, :] = imputer.fit_transform(data)

# Check for missing values after imputation
print("\nMissing values after imputation:")
print(data.isnull().sum())

# Handle duplicate rows
initial_rows = data.shape[0]
data.drop_duplicates(inplace=True)
final_rows = data.shape[0]
print(f"\nDuplicate rows removed: {initial_rows - final_rows}")

# Identify and handle outliers (using z-score method)
z_scores = np.abs(stats.zscore(data.select_dtypes(include=np.number)))
data = data[(z_scores < 3).all(axis=1)]
print("\nData shape after outlier removal:", data.shape)

# Addressing imbalanced data (using SMOTE)
X = data.drop(target_column_name, axis=1)
y = data[target_column_name]

# Data balance before SMOTE
print("\nClass distribution before SMOTE:")
print(y.value_counts())

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# Data balance after SMOTE
print("\nClass distribution after SMOTE:")
print(y_res.value_counts())

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# Step 2: Applying Machine Learning Models

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
    "AdaBoost": AdaBoostClassifier(),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

# Ensemble models
voting_clf = VotingClassifier(estimators=[
    ('lr', LogisticRegression(max_iter=1000)), 
    ('rf', RandomForestClassifier()), 
    ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss'))
], voting='soft')

stacking_clf = StackingClassifier(
    estimators=[
        ('lr', LogisticRegression(max_iter=1000)),
        ('dt', DecisionTreeClassifier()),
        ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss'))
    ],
    final_estimator=RandomForestClassifier()
)

# Hybrid models
hybrid_model_1 = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', voting_clf)
])

hybrid_model_2 = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', stacking_clf)
])

all_models = {**models, "Voting Classifier": voting_clf, "Stacking Classifier": stacking_clf, "Hybrid Model 1": hybrid_model_1, "Hybrid Model 2": hybrid_model_2}

# Step 3: Evaluate Models
results = {}
timing = {}
metrics = {}

for name, model in all_models.items():
    start_time = time.time()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    end_time = time.time()
    
    timing[name] = end_time - start_time
    results[name] = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred),
        'ROC AUC': roc_auc_score(y_test, y_pred)
    }
    metrics[name] = y_pred

# Step 4: Illustrating Results

# Performance metrics
performance_df = pd.DataFrame(results).T
performance_df['Training Time (s)'] = pd.Series(timing)

# Visualizing Results
plt.figure(figsize=(14, 7))
sns.barplot(x=performance_df.index, y=performance_df['Accuracy'], palette='viridis')
plt.title('Model Performance Comparison (Accuracy)')
plt.xlabel('Model')
plt.ylabel('Accuracy')
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(14, 7))
sns.barplot(x=performance_df.index, y=performance_df['ROC AUC'], palette='viridis')
plt.title('Model Performance Comparison (ROC AUC)')
plt.xlabel('Model')
plt.ylabel('ROC AUC')
plt.xticks(rotation=45)
plt.show()

# Detailed explanation and summary
performance_df.sort_values(by='Accuracy', ascending=False, inplace=True)
print("Detailed Performance Metrics:\n", performance_df)

# Display the class distribution before and after SMOTE
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
sns.countplot(x=y, ax=ax[0], palette='viridis')
ax[0].set_title('Class Distribution Before SMOTE')
sns.countplot(x=y_res, ax=ax[1], palette='viridis')
ax[1].set_title('Class Distribution After SMOTE')
plt.show()

# Plot ROC curves for the best models
plt.figure(figsize=(14, 7))
for name, model in all_models.items():
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc_score(y_test, y_proba):.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curves')
plt.legend(loc='lower right')
plt.show()

# Plot correlation matrix
corr_matrix = data.corr()
plt.figure(figsize=(14, 12))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# Confusion matrix for the best model
best_model_name = performance_df.index[0]
best_model = all_models[best_model_name]
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title(f'Confusion Matrix for {best_model_name}')
plt.show()

# Displaying all metrics for each model
for name, preds in metrics.items():
    print(f"Metrics for {name}:")
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"Precision: {precision_score(y_test, preds):.4f}")
    print(f"Recall: {recall_score(y_test, preds):.4f}")
    print(f"F1 Score: {f1_score(y_test, preds):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, preds):.4f}")
    print("\n")


# In[28]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt
from sklearn.exceptions import UndefinedMetricWarning
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k2.csv')

# Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Show summary of cleaned data
print(data.describe())

# Balance data (SMOTE, ADASYN, and original)
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_scaled, y)

# ADASYN
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X_scaled, y)

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_smote_train, X_smote_test, y_smote_train, y_smote_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)
X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test = train_test_split(X_adasyn, y_adasyn, test_size=0.3, random_state=42)

# Define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB()
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
}

# Evaluation function
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    
    for model_name, model in models.items():
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        # Cross-validation
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models

# Performance metrics plotting
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

    fig, ax = plt.subplots(figsize=(15, 10))
    metrics_df.drop(columns=['CV Accuracy']).plot(kind='bar', ax=ax)
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xlabel('Models')
    plt.ylabel('Scores')
    plt.xticks(rotation=45)
    plt.legend(loc='best')
    plt.show()

# Confusion matrices plotting
def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(15, 15))
    axes = axes.flatten()

    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')

    plt.tight_layout()
    plt.show()

# ROC curves plotting
def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.show()

# Original dataset evaluation
print("Evaluating models with original dataset...")
original_results, original_best_models = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')

# SMOTE dataset evaluation
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models = evaluate_models(X_smote_train, X_smote_test, y_smote_train, y_smote_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_smote_test, y_smote_test, title_prefix='SMOTE')

# ADASYN dataset evaluation
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models = evaluate_models(X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_adasyn_test, y_adasyn_test, title_prefix='ADASYN')


# In[32]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, BaggingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectFromModel, RFE
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
from sklearn.exceptions import UndefinedMetricWarning
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k6.csv')

# Check for and remove duplicate rows
data.drop_duplicates(inplace=True)

# Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Show summary of cleaned data
print(data.describe())

# Chart to show sample sizes before imbalance techniques
sample_sizes = [len(data[data['cardio'] == 0]), len(data[data['cardio'] == 1])]
labels = ['Negative Cardio', 'Positive Cardio']

plt.figure(figsize=(8, 6))
plt.bar(labels, sample_sizes, color=['blue', 'red'])
plt.xlabel('Cardiovascular Disease')
plt.ylabel('Sample Size')
plt.title('Sample Sizes Before Applying Imbalance Techniques')
plt.grid(True)
plt.show()

# Balance data (SMOTE, ADASYN, and original)
X = data.drop(columns=['cardio'])
y = data['cardio']

# Define categorical and numerical features
categorical_features = ['categorical_column1', 'categorical_column2']  # Replace with actual column names
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),  # Replace with appropriate strategy
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Feature selection
selector = SelectFromModel(estimator=RandomForestClassifier(), max_features=10)  # Example with RandomForestClassifier
X_selected = selector.fit_transform(X, y)

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.3, random_state=42)

# SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_train, y_train)

# ADASYN
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X_train, y_train)

# Define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'Voting Classifier': VotingClassifier(estimators=[
                                        ('lr', LogisticRegression(max_iter=1000)),
                                        ('rf', RandomForestClassifier()),
                                        ('gnb', GaussianNB())],
                                         voting='soft'),
    'Bagging Classifier': BaggingClassifier(base_estimator=DecisionTreeClassifier(), n_estimators=10, random_state=42),
    'Random Forest + XGBoost': [
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier())
    ],
    'Neural Network': Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPClassifier())
    ]),
    'Random Forest + Gradient Boosting': VotingClassifier(estimators=[
                                        ('rf', RandomForestClassifier()),
                                        ('gb', GradientBoostingClassifier())],
                                         voting='soft'),
    'Decision Tree + KNN': Pipeline([
                                ('dt', DecisionTreeClassifier()),
                                ('knn', KNeighborsClassifier())
                            ])
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'Voting Classifier': {'lr__C': [0.01, 0.1, 1, 10, 100]},
    'Bagging Classifier': {'n_estimators': [10, 20, 50]},
    'Random Forest + XGBoost': {'rf__n_estimators': [50, 100, 200], 'xgb__n_estimators': [50, 100, 200]},
    'Neural Network': {'mlp__hidden_layer_sizes': [(50,), (100,), (50, 50)]},
    'Random Forest + Gradient Boosting': {'rf__n_estimators': [50, 100, 200], 'gb__n_estimators': [50, 100, 200]},
    'Decision Tree + KNN': {'dt__max_depth': [3, 5, 10, None], 'knn__n_neighbors': [3, 5, 7, 9]}
}

# Evaluation function
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    
    for model_name, model in models.items():
        if isinstance(model, list):  # For ensemble models like Random Forest + XGBoost
            model = Pipeline(model)
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        # Cross-validation
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models

# Performance metrics plotting
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

    fig, ax = plt.subplots(figsize=(15, 10))
    metrics_df.drop(columns=['CV Accuracy']).plot(kind='bar', ax=ax)
    ax.set_title(f'{title_prefix} Model Performance Metrics')
    ax.set_ylabel('Scores')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
    plt.tight_layout()
    plt.show()

# Confusion matrices plotting
def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(15, 15))
    axes = axes.flatten()

    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')

    plt.tight_layout()
    plt.show()

# ROC curves plotting
def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.show()

# Original dataset evaluation
print("Evaluating models with original dataset...")
original_results, original_best_models = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')

# SMOTE dataset evaluation
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models = evaluate_models(X_smote, X_test, y_smote, y_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_test, y_test, title_prefix='SMOTE')

# ADASYN dataset evaluation
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models = evaluate_models(X_adasyn, X_test, y_adasyn, y_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_test, y_test, title_prefix='ADASYN')


# In[34]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, BaggingClassifier, StackingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.exceptions import UndefinedMetricWarning
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k6.csv')

# Data Preprocessing
## Handle duplicates
data = data.drop_duplicates()

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

## Check for missing values
missing_values = data.isnull().sum()
print(f"Missing values in each column:\n{missing_values}")

## Handle missing values if any (e.g., fill with mean or median)
data = data.fillna(data.median())

## Show summary of cleaned data
print(data.describe())

## Visualize feature correlations with the target
correlation_matrix = data.corr()
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Feature Correlation Matrix')
plt.show()

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Visualize target distribution before balancing
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title('Target Distribution Before Balancing')
plt.show()
print(f"Target counts before balancing:\n{y.value_counts()}")

# Balancing the Dataset
## SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_scaled, y)

## ADASYN
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X_scaled, y)

# Visualize target distribution after balancing
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.countplot(x=y_smote)
plt.title('Target Distribution After SMOTE')
print(f"Target counts after SMOTE:\n{pd.Series(y_smote).value_counts()}")

plt.subplot(1, 2, 2)
sns.countplot(x=y_adasyn)
plt.title('Target Distribution After ADASYN')
print(f"Target counts after ADASYN:\n{pd.Series(y_adasyn).value_counts()}")
plt.show()

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_smote_train, X_smote_test, y_smote_train, y_smote_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)
X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test = train_test_split(X_adasyn, y_adasyn, test_size=0.3, random_state=42)

# Define Models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=500),
    'Voting Classifier': VotingClassifier(estimators=[
        ('lr', LogisticRegression(max_iter=1000)),
        ('rf', RandomForestClassifier()),
        ('gb', GradientBoostingClassifier())
    ], voting='soft'),
    'Bagging Classifier': BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=10, random_state=42),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier())
    ], final_estimator=LogisticRegression(max_iter=1000))
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'MLP': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'alpha': [0.0001, 0.001, 0.01], 'learning_rate': ['constant', 'adaptive']}
}

# Evaluation function
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time

        # Cross-validation
        cv_scores = cross_val_score(best_models[model_name], X_train, y_train, cv=3)
        y_pred = best_models[model_name].predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, best_models[model_name].predict_proba(X_test)[:, 1])
        
        results[model_name] = {
            'CV Accuracy': cv_scores.mean(),
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred),
            'Time': elapsed_time
        }
    
    return results, best_models, times

# Plotting Function
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix', 'Time'])

    fig, ax = plt.subplots(figsize=(15, 10))
    metrics_df.drop(columns=['CV Accuracy']).plot(kind='bar', ax=ax)
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xlabel('Models')
    plt.ylabel('Scores')
    plt.xticks(rotation=45)
    plt.legend(loc='best')
    plt.show()

# Confusion matrices plotting
def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(20, 20))
    axes = axes.flatten()

    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')

    plt.tight_layout()
    plt.show()

# ROC curves plotting
def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.show()

# Time cost plotting
def plot_time_cost(times, title_prefix=''):
    times_df = pd.Series(times).sort_values()
    times_df.plot(kind='barh', figsize=(12, 8))
    plt.title(f'{title_prefix} Model Training Time Cost')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Models')
    plt.show()

# Original dataset evaluation
print("Evaluating models with original dataset...")
original_results, original_best_models, original_times = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')
plot_time_cost(original_times, title_prefix='Original')

# SMOTE dataset evaluation
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models, smote_times = evaluate_models(X_smote_train, X_smote_test, y_smote_train, y_smote_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_smote_test, y_smote_test, title_prefix='SMOTE')
plot_time_cost(smote_times, title_prefix='SMOTE')

# ADASYN dataset evaluation
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models, adasyn_times = evaluate_models(X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_adasyn_test, y_adasyn_test, title_prefix='ADASYN')
plot_time_cost(adasyn_times, title_prefix='ADASYN')


# In[9]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'  # Adjust the file path as necessary
data = pd.read_csv(file_path)

# Display Summary Statistics
summary_statistics = data.describe()
print("Summary Statistics:\n", summary_statistics)

# Check for Missing Values
missing_values = data.isnull().sum()
print(f"Missing values in each column:\n{missing_values}")

# Handle Missing Values if any (e.g., fill with mean or median)
data = data.fillna(data.median())

# Handle Duplicates
data = data.drop_duplicates()

# Visualize Correlations
correlation_matrix = data.corr()
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Feature Correlation Matrix')
plt.show()

# Handle Outliers (Example for BMI)
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

# Checking Target Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='cardio', data=data)
plt.title('Target Distribution')
plt.show()
print(f"Target counts:\n{data['cardio'].value_counts()}")


# In[4]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, BaggingClassifier, StackingClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k6.csv')

# Data Preprocessing
## Handle duplicates
data = data.drop_duplicates()

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

## Check for missing values
missing_values = data.isnull().sum()
print(f"Missing values in each column:\n{missing_values}")

## Handle missing values if any (e.g., fill with mean or median)
data = data.fillna(data.median())

## Show summary of cleaned data
print(data.describe())

## Visualize feature correlations with the target
correlation_matrix = data.corr()
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Feature Correlation Matrix')
plt.show()

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Visualize target distribution before balancing
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title('Target Distribution Before Balancing')
plt.show()
print(f"Target counts before balancing:\n{y.value_counts()}")

# Balancing the Dataset
## SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_scaled, y)

## ADASYN
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X_scaled, y)

# Visualize target distribution after balancing
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.countplot(x=y_smote)
plt.title('Target Distribution After SMOTE')
print(f"Target counts after SMOTE:\n{pd.Series(y_smote).value_counts()}")

plt.subplot(1, 2, 2)
sns.countplot(x=y_adasyn)
plt.title('Target Distribution After ADASYN')
print(f"Target counts after ADASYN:\n{pd.Series(y_adasyn).value_counts()}")
plt.show()

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_smote_train, X_smote_test, y_smote_train, y_smote_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)
X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test = train_test_split(X_adasyn, y_adasyn, test_size=0.3, random_state=42)

# Define Models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=500),
    'Voting Classifier': VotingClassifier(estimators=[
        ('lr', LogisticRegression(max_iter=1000)),
        ('rf', RandomForestClassifier()),
        ('gb', GradientBoostingClassifier())
    ], voting='soft'),
    'Bagging Classifier': BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=10, random_state=42),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier())
    ], final_estimator=LogisticRegression(max_iter=1000)),
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'MLP': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'alpha': [0.0001, 0.001, 0.01], 'learning_rate': ['constant', 'adaptive']}
}

# Evaluation function
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time

        y_pred = best_models[model_name].predict(X_test)
        y_pred_proba = best_models[model_name].predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results[model_name] = {
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models, times

# Performance metrics plotting
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

    fig, ax = plt.subplots(figsize=(15, 10))
    metrics_df.drop(columns=['Test Accuracy']).plot(kind='bar', ax=ax)
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xlabel('Models')
    plt.ylabel('Scores')
    plt.xticks(rotation=45)
    plt.legend(loc='best')
    plt.show()

# Confusion matrices plotting
def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(15, 20))
    axes = axes.flatten()

    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')

    plt.tight_layout()
    plt.show()

# ROC curves plotting
def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.show()

# Time cost plotting
def plot_time_cost(times, title_prefix=''):
    times_df = pd.Series(times).sort_values()
    times_df.plot(kind='barh', figsize=(12, 8))
    plt.title(f'{title_prefix} Model Training Time Cost')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Models')
    plt.show()

# Original dataset evaluation
print("Evaluating models with original dataset...")
original_results, original_best_models, original_times = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')
plot_time_cost(original_times, title_prefix='Original')

# SMOTE dataset evaluation
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models, smote_times = evaluate_models(X_smote_train, X_smote_test, y_smote_train, y_smote_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_smote_test, y_smote_test, title_prefix='SMOTE')
plot_time_cost(smote_times, title_prefix='SMOTE')

# ADASYN dataset evaluation
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models, adasyn_times = evaluate_models(X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_adasyn_test, y_adasyn_test, title_prefix='ADASYN')
plot_time_cost(adasyn_times, title_prefix='ADASYN')


# In[6]:


get_ipython().system('pip install lightgbm catboost')


# In[7]:


import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, BaggingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k6.csv')

# Data Preprocessing
## Handle duplicates
data = data.drop_duplicates()

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

## Check for missing values
missing_values = data.isnull().sum()
print(f"Missing values in each column:\n{missing_values}")

## Handle missing values (e.g., fill with mean or median)
data = data.fillna(data.median())

## Summary of cleaned data
print(data.describe())

## Visualize feature correlations with the target
correlation_matrix = data.corr()
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Feature Correlation Matrix')
plt.show()

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Visualize target distribution before balancing
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title('Target Distribution Before Balancing')
plt.show()
print(f"Target counts before balancing:\n{y.value_counts()}")

# Balancing the Dataset
## SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_scaled, y)

## ADASYN
adasyn = ADASYN(random_state=42)
X_adasyn, y_adasyn = adasyn.fit_resample(X_scaled, y)

# Visualize target distribution after balancing
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.countplot(x=y_smote)
plt.title('Target Distribution After SMOTE')
print(f"Target counts after SMOTE:\n{pd.Series(y_smote).value_counts()}")

plt.subplot(1, 2, 2)
sns.countplot(x=y_adasyn)
plt.title('Target Distribution After ADASYN')
print(f"Target counts after ADASYN:\n{pd.Series(y_adasyn).value_counts()}")
plt.show()

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_smote_train, X_smote_test, y_smote_train, y_smote_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=42)
X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test = train_test_split(X_adasyn, y_adasyn, test_size=0.3, random_state=42)

# Define Models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'LightGBM': LGBMClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'SVM': SVC(probability=True),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=500),
    'Voting Classifier': VotingClassifier(estimators=[
        ('lr', LogisticRegression(max_iter=1000)),
        ('rf', RandomForestClassifier()),
        ('gb', GradientBoostingClassifier())
    ], voting='soft'),
    'Bagging Classifier': BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=10, random_state=42),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier())
    ], final_estimator=LogisticRegression(max_iter=1000)),
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Decision Tree': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5, 10]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'CatBoost': {'iterations': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'depth': [3, 5, 10]},
    'SVM': {'C': [0.1, 1, 10], 'gamma': [0.01, 0.1, 1]},
    'KNN': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'MLP': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'alpha': [0.0001, 0.001, 0.01], 'learning_rate': ['constant', 'adaptive']}
}

# Evaluation function
def evaluate_models(X_train, X_test, y_train, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_models[model_name] = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time

        y_pred = best_models[model_name].predict(X_test)
        y_pred_proba = best_models[model_name].predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results[model_name] = {
            'Test Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1,
            'AUC': auc,
            'Confusion Matrix': confusion_matrix(y_test, y_pred)
        }
    
    return results, best_models, times

# Performance metrics plotting
def plot_performance_metrics(results, title_prefix=''):
    metrics_df = pd.DataFrame(results).T.drop(columns=['Confusion Matrix'])

    fig, ax = plt.subplots(figsize=(15, 10))
    metrics_df.drop(columns=['Test Accuracy']).plot(kind='bar', ax=ax, colormap='viridis')
    plt.title(f'{title_prefix} Model Performance Metrics')
    plt.xlabel('Models')
    plt.ylabel('Scores')
    plt.xticks(rotation=45)
    plt.legend(loc='best')
    plt.grid(axis='y')
    plt.show()

# Confusion matrices plotting
def plot_confusion_matrices(results, title_prefix=''):
    fig, axes = plt.subplots(nrows=5, ncols=3, figsize=(15, 25))
    axes = axes.flatten()

    for i, (model_name, metrics) in enumerate(results.items()):
        cm = metrics['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=axes[i], xticks_rotation='vertical')
        axes[i].set_title(f'{title_prefix} {model_name}')

    plt.tight_layout()
    plt.show()

# ROC curves plotting
def plot_roc_curves(results, best_models, X_test, y_test, title_prefix=''):
    fig, ax = plt.subplots(figsize=(10, 8))
    for model_name, model in best_models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results[model_name]["AUC"]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title_prefix} Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.grid()
    plt.show()

# Time cost plotting
def plot_time_cost(times, title_prefix=''):
    times_df = pd.Series(times).sort_values()
    times_df.plot(kind='barh', figsize=(12, 8), color='teal')
    plt.title(f'{title_prefix} Model Training Time Cost')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Models')
    plt.grid(axis='x')
    plt.show()

# Original dataset evaluation
print("Evaluating models with original dataset...")
original_results, original_best_models, original_times = evaluate_models(X_train, X_test, y_train, y_test)
plot_performance_metrics(original_results, title_prefix='Original')
plot_confusion_matrices(original_results, title_prefix='Original')
plot_roc_curves(original_results, original_best_models, X_test, y_test, title_prefix='Original')
plot_time_cost(original_times, title_prefix='Original')

# SMOTE dataset evaluation
print("Evaluating models with SMOTE dataset...")
smote_results, smote_best_models, smote_times = evaluate_models(X_smote_train, X_smote_test, y_smote_train, y_smote_test)
plot_performance_metrics(smote_results, title_prefix='SMOTE')
plot_confusion_matrices(smote_results, title_prefix='SMOTE')
plot_roc_curves(smote_results, smote_best_models, X_smote_test, y_smote_test, title_prefix='SMOTE')
plot_time_cost(smote_times, title_prefix='SMOTE')

# ADASYN dataset evaluation
print("Evaluating models with ADASYN dataset...")
adasyn_results, adasyn_best_models, adasyn_times = evaluate_models(X_adasyn_train, X_adasyn_test, y_adasyn_train, y_adasyn_test)
plot_performance_metrics(adasyn_results, title_prefix='ADASYN')
plot_confusion_matrices(adasyn_results, title_prefix='ADASYN')
plot_roc_curves(adasyn_results, adasyn_best_models, X_adasyn_test, y_adasyn_test, title_prefix='ADASYN')
plot_time_cost(adasyn_times, title_prefix='ADASYN')


# In[11]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k6.csv')

# Data Preprocessing
## Handle duplicates
data = data.drop_duplicates()

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

## Handle missing values (fill with median)
data = data.fillna(data.median())

# Summary of cleaned data
print(data.describe())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Visualize target distribution
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title('Target Distribution')
plt.show()
print(f"Target counts:\n{y.value_counts()}")

# Split data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Define Models
models = {
    'RandomForest': RandomForestClassifier(),
    'Hybrid Model (RF + DT)': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier()),
        ('dt', DecisionTreeClassifier())
    ], voting='soft'),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

# Grids for hyperparameter tuning
param_grids = {
    'RandomForest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Hybrid Model (RF + DT)': {'rf__n_estimators': [50, 100, 200], 'rf__max_depth': [None, 10, 20], 'dt__max_depth': [5, 10, 20]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
        val_accuracy = accuracy_score(y_val, y_val_pred)
        val_precision = precision_score(y_val, y_val_pred)
        val_recall = recall_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        val_auc = roc_auc_score(y_val, y_val_pred_proba)

        # Test performance
        y_test_pred = best_model.predict(X_test)
        y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_auc = roc_auc_score(y_test, y_test_pred_proba)
        
        results[model_name] = {
            'Validation': {
                'Accuracy': val_accuracy,
                'Precision': val_precision,
                'Recall': val_recall,
                'F1-score': val_f1,
                'AUC': val_auc
            },
            'Test': {
                'Accuracy': test_accuracy,
                'Precision': test_precision,
                'Recall': test_recall,
                'F1-score': test_f1,
                'AUC': test_auc
            }
        }
        best_models[model_name] = best_model

    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
for model_name, result in results.items():
    print(f"\nModel: {model_name}")
    print(f"Training Time: {times[model_name]:.2f} seconds")
    print("Validation Performance:")
    for metric, value in result['Validation'].items():
        print(f"  {metric}: {value:.4f}")
    print("Test Performance:")
    for metric, value in result['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Plot Confusion Matrices
for model_name, model in best_models.items():
    plt.figure(figsize=(10, 4))
    plt.suptitle(f'Confusion Matrices for {model_name}', fontsize=16)

    # Validation Confusion Matrix
    plt.subplot(1, 2, 1)
    ConfusionMatrixDisplay.from_estimator(model, X_val, y_val, ax=plt.gca(), cmap='Blues')
    plt.title('Validation Set')

    # Test Confusion Matrix
    plt.subplot(1, 2, 2)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=plt.gca(), cmap='Blues')
    plt.title('Test Set')

    plt.show()


# In[12]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k6.csv')

# Initial dataset size
print(f"Initial dataset size: {data.shape}")

# Data Preprocessing
## Handle duplicates
data = data.drop_duplicates()

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

## Handle missing values (fill with median)
data = data.fillna(data.median())

# Preprocessed dataset size
print(f"Preprocessed dataset size: {data.shape}")

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Visualize target distribution
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title('Target Distribution')
plt.show()
print(f"Target counts:\n{y.value_counts()}")

# Split data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Sample sizes
print(f"Training set size: {X_train.shape}")
print(f"Validation set size: {X_val.shape}")
print(f"Test set size: {X_test.shape}")

# Define Models
models = {
    'RandomForest': RandomForestClassifier(),
    'GradientBoosting': GradientBoostingClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'DecisionTree': DecisionTreeClassifier(),
    'LogisticRegression': LogisticRegression(max_iter=1000),
    'KNeighbors': KNeighborsClassifier(),
    'NaiveBayes': GaussianNB(),
    'SVC': SVC(probability=True)
}

# Grids for hyperparameter tuning
param_grids = {
    'RandomForest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'GradientBoosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging': {'n_estimators': [50, 100, 200]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'DecisionTree': {'max_depth': [None, 5, 10, 20]},
    'LogisticRegression': {'C': [0.1, 1, 10]},
    'KNeighbors': {'n_neighbors': [3, 5, 7]},
    'SVC': {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
        val_accuracy = accuracy_score(y_val, y_val_pred)
        val_precision = precision_score(y_val, y_val_pred)
        val_recall = recall_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        val_auc = roc_auc_score(y_val, y_val_pred_proba)

        # Test performance
        y_test_pred = best_model.predict(X_test)
        y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_auc = roc_auc_score(y_test, y_test_pred_proba)
        
        results[model_name] = {
            'Validation': {
                'Accuracy': val_accuracy,
                'Precision': val_precision,
                'Recall': val_recall,
                'F1-score': val_f1,
                'AUC': val_auc
            },
            'Test': {
                'Accuracy': test_accuracy,
                'Precision': test_precision,
                'Recall': test_recall,
                'F1-score': test_f1,
                'AUC': test_auc
            }
        }
        best_models[model_name] = best_model

    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
for model_name, result in results.items():
    print(f"\nModel: {model_name}")
    print(f"Training Time: {times[model_name]:.2f} seconds")
    print("Validation Performance:")
    for metric, value in result['Validation'].items():
        print(f"  {metric}: {value:.4f}")
    print("Test Performance:")
    for metric, value in result['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Plot Confusion Matrices
for model_name, model in best_models.items():
    plt.figure(figsize=(10, 4))
    plt.suptitle(f'Confusion Matrices for {model_name}', fontsize=16)

    # Validation Confusion Matrix
    plt.subplot(1, 2, 1)
    ConfusionMatrixDisplay.from_estimator(model, X_val, y_val, ax=plt.gca(), cmap='Blues')
    plt.title('Validation Set')

    # Test Confusion Matrix
    plt.subplot(1, 2, 2)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=plt.gca(), cmap='Blues')
    plt.title('Test Set')

    plt.show()

# Plot ROC Curves
plt.figure(figsize=(15, 10))
for model_name, model in best_models.items():
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.4f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curves')
plt.legend(loc='lower right')
plt.show()


# In[13]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k6.csv')

# Initial dataset size
print(f"Initial dataset size: {data.shape}")

# Data Preprocessing
## Handle duplicates
data = data.drop_duplicates()

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

## Handle missing values (fill with median)
data = data.fillna(data.median())

# Preprocessed dataset size
print(f"Preprocessed dataset size: {data.shape}")

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Visualize target distribution
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title('Target Distribution')
plt.show()
print(f"Target counts:\n{y.value_counts()}")

# Split data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Sample sizes
print(f"Training set size: {X_train.shape}")
print(f"Validation set size: {X_val.shape}")
print(f"Test set size: {X_test.shape}")

# Define Models
models = {
    'RandomForest': RandomForestClassifier(),
    'GradientBoosting': GradientBoostingClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'DecisionTree': DecisionTreeClassifier(),
    'LogisticRegression': LogisticRegression(max_iter=1000),
    'KNeighbors': KNeighborsClassifier(),
    'NaiveBayes': GaussianNB(),
    'WeightedAgingEnsemble': GradientBoostingClassifier(),  # Placeholder for Weighted Aging Classifier Ensemble
    'HeartDiseasePredictionModel': RandomForestClassifier(),  # Placeholder for HDPM
    'CNN': RandomForestClassifier(),  # Placeholder for CNN, replace with actual CNN model
    'HybridEnsembleVC': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier()), 
        ('gb', GradientBoostingClassifier()), 
        ('adb', AdaBoostClassifier())
    ], voting='soft')
}

# Grids for hyperparameter tuning
param_grids = {
    'RandomForest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'GradientBoosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging': {'n_estimators': [50, 100, 200]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 10]},
    'DecisionTree': {'max_depth': [None, 5, 10, 20]},
    'LogisticRegression': {'C': [0.1, 1, 10]},
    'KNeighbors': {'n_neighbors': [3, 5, 7]},
    'NaiveBayes': {},
    'WeightedAgingEnsemble': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'HeartDiseasePredictionModel': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CNN': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},  # Placeholder
    'HybridEnsembleVC': {'weights': [[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
        val_accuracy = accuracy_score(y_val, y_val_pred)
        val_precision = precision_score(y_val, y_val_pred)
        val_recall = recall_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        val_auc = roc_auc_score(y_val, y_val_pred_proba)

        # Test performance
        y_test_pred = best_model.predict(X_test)
        y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_auc = roc_auc_score(y_test, y_test_pred_proba)
        
        results[model_name] = {
            'Validation': {
                'Accuracy': val_accuracy,
                'Precision': val_precision,
                'Recall': val_recall,
                'F1-score': val_f1,
                'AUC': val_auc
            },
            'Test': {
                'Accuracy': test_accuracy,
                'Precision': test_precision,
                'Recall': test_recall,
                'F1-score': test_f1,
                'AUC': test_auc
            }
        }
        best_models[model_name] = best_model

    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
for model_name, result in results.items():
    print(f"\nModel: {model_name}")
    print(f"Training Time: {times[model_name]:.2f} seconds")
    print("Validation Performance:")
    for metric, value in result['Validation'].items():
        print(f"  {metric}: {value:.4f}")
    print("Test Performance:")
    for metric, value in result['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Plot Confusion Matrices
for model_name, model in best_models.items():
    plt.figure(figsize=(10, 4))
    plt.suptitle(f'Confusion Matrices for {model_name}', fontsize=16)

    # Validation Confusion Matrix
    plt.subplot(1, 2, 1)
    ConfusionMatrixDisplay.from_estimator(model, X_val, y_val, ax=plt.gca(), cmap='Blues')
    plt.title('Validation Set')

    # Test Confusion Matrix
    plt.subplot(1, 2, 2)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=plt.gca(), cmap='Blues')
    plt.title('Test Set')

    plt.show()

# Plot ROC Curves
plt.figure(figsize=(15, 10))
for model_name, model in best_models.items():
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    auc_score = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.4f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

# Plot training times
plt.figure(figsize=(10, 6))
sns.barplot(x=list(times.keys()), y=list(times.values()))
plt.title('Training Time Comparison')
plt.xlabel('Model')
plt.ylabel('Training Time (seconds)')
plt.xticks(rotation=45)
plt.show()


# In[15]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# Load dataset
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k6.csv')

# Initial dataset size
print(f"Initial dataset size: {data.shape}")

# Data Preprocessing
## Handle duplicates
data = data.drop_duplicates()

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

## Handle missing values (fill with median)
data = data.fillna(data.median())

# Preprocessed dataset size
print(f"Preprocessed dataset size: {data.shape}")

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA for QMBC
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# Visualize target distribution
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title('Target Distribution')
plt.show()
print(f"Target counts:\n{y.value_counts()}")

# Split data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Sample sizes
print(f"Training set size: {X_train.shape}")
print(f"Validation set size: {X_val.shape}")
print(f"Test set size: {X_test.shape}")

# Define Models
models = {
    'QMBC with ANOVA PCA': RandomForestClassifier(),
    'CART Classification': DecisionTreeClassifier(),
    'Rotation Forest Ensemble with RF': RandomForestClassifier(),
    'Hybrid ML model': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier()), 
        ('gb', GradientBoostingClassifier()), 
        ('adb', AdaBoostClassifier())
    ], voting='soft')
}

# Grids for hyperparameter tuning
param_grids = {
    'QMBC with ANOVA PCA': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CART Classification': {'max_depth': [None, 5, 10, 20]},
    'Rotation Forest Ensemble with RF': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Hybrid ML model': {'weights': [[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
        val_accuracy = accuracy_score(y_val, y_val_pred)
        val_precision = precision_score(y_val, y_val_pred)
        val_recall = recall_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        val_auc = roc_auc_score(y_val, y_val_pred_proba)

        # Test performance
        y_test_pred = best_model.predict(X_test)
        y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_auc = roc_auc_score(y_test, y_test_pred_proba)
        
        results[model_name] = {
            'Validation': {
                'Accuracy': val_accuracy,
                'Precision': val_precision,
                'Recall': val_recall,
                'F1-score': val_f1,
                'AUC': val_auc
            },
            'Test': {
                'Accuracy': test_accuracy,
                'Precision': test_precision,
                'Recall': test_recall,
                'F1-score': test_f1,
                'AUC': test_auc
            }
        }
        best_models[model_name] = best_model

    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
for model_name, result in results.items():
    print(f"\nModel: {model_name}")
    print(f"Training Time: {times[model_name]:.2f} seconds")
    print("Validation Performance:")
    for metric, value in result['Validation'].items():
        print(f"  {metric}: {value:.4f}")
    print("Test Performance:")
    for metric, value in result['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Plot Confusion Matrices
for model_name, model in best_models.items():
    plt.figure(figsize=(10, 4))
    plt.suptitle(f'Confusion Matrices for {model_name}', fontsize=16)

    # Validation Confusion Matrix
    plt.subplot(1, 2, 1)
    ConfusionMatrixDisplay.from_estimator(model, X_val, y_val, ax=plt.gca(), cmap='Blues')
    plt.title('Validation Set')

    # Test Confusion Matrix
    plt.subplot(1, 2, 2)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=plt.gca(), cmap='Blues')
    plt.title('Test Set')

    plt.show()

# Plot ROC Curves
plt.figure(figsize=(15, 10))
for model_name, model in best_models.items():
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    auc_score = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.4f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

# Plot training times
plt.figure(figsize=(10, 6))
sns.barplot(x=list(times.keys()), y=list(times.values()))
plt.title('Training Time Comparison')
plt.xlabel('Model')
plt.ylabel('Training Time (seconds)')
plt.xticks(rotation=45)
plt.show()

# Plot Performance Metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC']
for metric in metrics:
    val_scores = [results[model]['Validation'][metric] for model in results]
    test_scores = [results[model]['Test'][metric] for model in results]

    x = list(results.keys())
    
    plt.figure(figsize=(14, 8))
    width = 0.4  # the width of the bars
    plt.bar(np.arange(len(x)) - width/2, val_scores, width, label='Validation')
    plt.bar(np.arange(len(x)) + width/2, test_scores, width, label='Test')
    plt.title(f'{metric} Comparison')
    plt.xlabel('Model')
    plt.ylabel(metric)
    plt.xticks(np.arange(len(x)), x, rotation=45)
    plt.legend()
    plt.show()


# In[18]:


pip install pandas numpy scikit-learn xgboost matplotlib seaborn


# In[19]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'
data = pd.read_csv(file_path)

# Initial dataset size
print(f"Initial dataset size: {data.shape}")

# Data Preprocessing
## Handle duplicates
data = data.drop_duplicates()

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])

## Handle missing values (fill with median)
data = data.fillna(data.median())

# Preprocessed dataset size
print(f"Preprocessed dataset size: {data.shape}")

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA for QMBC
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# Visualize target distribution
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title('Target Distribution')
plt.show()
print(f"Target counts:\n{y.value_counts()}")

# Split data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Sample sizes
print(f"Training set size: {X_train.shape}")
print(f"Validation set size: {X_val.shape}")
print(f"Test set size: {X_test.shape}")

# Define Models
models = {
    'QMBC with ANOVA PCA': RandomForestClassifier(),
    'CART Classification': DecisionTreeClassifier(),
    'Rotation Forest Ensemble with RF': RandomForestClassifier(),
    'Hybrid ML model': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier()), 
        ('gb', GradientBoostingClassifier()), 
        ('adb', AdaBoostClassifier())
    ], voting='soft'),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'Logistic Regression': LogisticRegression(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Grids for hyperparameter tuning
param_grids = {
    'QMBC with ANOVA PCA': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CART Classification': {'max_depth': [None, 5, 10, 20]},
    'Rotation Forest Ensemble with RF': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Hybrid ML model': {'weights': [[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging Classifier': {'n_estimators': [50, 100, 200]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
        val_accuracy = accuracy_score(y_val, y_val_pred)
        val_precision = precision_score(y_val, y_val_pred)
        val_recall = recall_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        val_auc = roc_auc_score(y_val, y_val_pred_proba)

        # Test performance
        y_test_pred = best_model.predict(X_test)
        y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_auc = roc_auc_score(y_test, y_test_pred_proba)
        
        results[model_name] = {
            'Validation': {
                'Accuracy': val_accuracy,
                'Precision': val_precision,
                'Recall': val_recall,
                'F1-score': val_f1,
                'AUC': val_auc
            },
            'Test': {
                'Accuracy': test_accuracy,
                'Precision': test_precision,
                'Recall': test_recall,
                'F1-score': test_f1,
                'AUC': test_auc
            }
        }
        best_models[model_name] = best_model

    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
for model_name, result in results.items():
    print(f"\nModel: {model_name}")
    print(f"Training Time: {times[model_name]:.2f} seconds")
    print("Validation Performance:")
    for metric, value in result['Validation'].items():
        print(f"  {metric}: {value:.4f}")
    print("Test Performance:")
    for metric, value in result['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Plot Confusion Matrices
for model_name, model in best_models.items():
    plt.figure(figsize=(10, 4))
    plt.suptitle(f'Confusion Matrices for {model_name}', fontsize=16)

    # Validation Confusion Matrix
    plt.subplot(1, 2, 1)
    ConfusionMatrixDisplay.from_estimator(model, X_val, y_val, ax=plt.gca(), cmap='Blues')
    plt.title('Validation Set')

    # Test Confusion Matrix
    plt.subplot(1, 2, 2)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=plt.gca(), cmap='Blues')
    plt.title('Test Set')

    plt.show()

# Plot ROC Curves
plt.figure(figsize=(15, 10))
for model_name, model in best_models.items():
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    auc_score = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.4f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

# Plot training times
plt.figure(figsize=(10, 6))
sns.barplot(x=list(times.keys()), y=list(times.values()))
plt.xticks(rotation=45, ha='right')
plt.xlabel('Models')
plt.ylabel('Training Time (seconds)')
plt.title('Training Time Comparison')
plt.show()

# Plot performance metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC']
for metric in metrics:
    val_scores = [results[model]['Validation'][metric] for model in results]
    test_scores = [results[model]['Test'][metric] for model in results]
    
    plt.figure(figsize=(14, 6))
    
    # Validation Scores
    plt.subplot(1, 2, 1)
    sns.barplot(x=list(results.keys()), y=val_scores)
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.title(f'Validation {metric} Comparison')
    
    # Test Scores
    plt.subplot(1, 2, 2)
    sns.barplot(x=list(results.keys()), y=test_scores)
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.title(f'Test {metric} Comparison')
    
    plt.tight_layout()
    plt.show()


# In[20]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'
data = pd.read_csv(file_path)

# Initial dataset size
print(f"Initial dataset size: {data.shape}")

# Data Preprocessing
## Handle duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
print("BMI outliers capped at the 99th percentile.")

## Handle missing values (fill with median)
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Preprocessed dataset size
print(f"Preprocessed dataset size: {data.shape}")

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA for dimensionality reduction
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# Visualize target distribution
plt.figure(figsize=(8, 6))
sns.countplot(x=y, palette='viridis')
plt.title('Target Distribution')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()
print(f"Target counts:\n{y.value_counts()}")

# Split data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Sample sizes
print(f"Training set size: {X_train.shape}")
print(f"Validation set size: {X_val.shape}")
print(f"Test set size: {X_test.shape}")

# Define Models
models = {
    'CART Classification': DecisionTreeClassifier(),
    'Rotation Forest Ensemble with RF': RandomForestClassifier(),
    'Hybrid ML model': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier()), 
        ('gb', GradientBoostingClassifier()), 
        ('adb', AdaBoostClassifier())
    ], voting='soft'),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'Logistic Regression': LogisticRegression(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'LightGBM': LGBMClassifier()
}

# Grids for hyperparameter tuning
param_grids = {
    'CART Classification': {'max_depth': [None, 5, 10, 20]},
    'Rotation Forest Ensemble with RF': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Hybrid ML model': {'weights': [[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging Classifier': {'n_estimators': [50, 100, 200]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
        val_accuracy = accuracy_score(y_val, y_val_pred)
        val_precision = precision_score(y_val, y_val_pred)
        val_recall = recall_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        val_auc = roc_auc_score(y_val, y_val_pred_proba)

        # Test performance
        y_test_pred = best_model.predict(X_test)
        y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_auc = roc_auc_score(y_test, y_test_pred_proba)
        
        results[model_name] = {
            'Validation': {
                'Accuracy': val_accuracy,
                'Precision': val_precision,
                'Recall': val_recall,
                'F1-score': val_f1,
                'AUC': val_auc
            },
            'Test': {
                'Accuracy': test_accuracy,
                'Precision': test_precision,
                'Recall': test_recall,
                'F1-score': test_f1,
                'AUC': test_auc
            }
        }
        best_models[model_name] = best_model

    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
for model_name, result in results.items():
    print(f"\nModel: {model_name}")
    print(f"Training Time: {times[model_name]:.2f} seconds")
    print("Validation Performance:")
    for metric, value in result['Validation'].items():
        print(f"  {metric}: {value:.4f}")
    print("Test Performance:")
    for metric, value in result['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Plot Confusion Matrices
for model_name, model in best_models.items():
    plt.figure(figsize=(12, 6))
    plt.suptitle(f'Confusion Matrices for {model_name}', fontsize=16)

    # Validation Confusion Matrix
    plt.subplot(1, 2, 1)
    ConfusionMatrixDisplay.from_estimator(model, X_val, y_val, ax=plt.gca(), cmap='Blues')
    plt.title('Validation Set')

    # Test Confusion Matrix
    plt.subplot(1, 2, 2)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=plt.gca(), cmap='Blues')
    plt.title('Test Set')

    plt.tight_layout()
    plt.show()

# Plot ROC Curves
plt.figure(figsize=(12, 8))
for model_name, model in best_models.items():
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    auc_score = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.4f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

# Plot training times
plt.figure(figsize=(10, 6))
sns.barplot(x=list(times.keys()), y=list(times.values()), palette='viridis')
plt.xticks(rotation=45, ha='right')
plt.xlabel('Models')
plt.ylabel('Training Time (seconds)')
plt.title('Training Time Comparison')
plt.show()

# Plot performance metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC']
for metric in metrics:
    val_scores = [results[model]['Validation'][metric] for model in results]
    test_scores = [results[model]['Test'][metric] for model in results]
    
    plt.figure(figsize=(14, 6))
    
    # Validation Scores
    plt.subplot(1, 2, 1)
    sns.barplot(x=list(results.keys()), y=val_scores, palette='viridis')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.title(f'Validation {metric} Comparison')
    
    # Test Scores
    plt.subplot(1, 2, 2)
    sns.barplot(x=list(results.keys()), y=test_scores, palette='viridis')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.title(f'Test {metric} Comparison')
    
    plt.tight_layout()
    plt.show()


# In[21]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

# Configuration for improved visualizations
plt.style.use('seaborn-darkgrid')
sns.set_context('notebook', font_scale=1.2)
warnings.filterwarnings('ignore', category=FutureWarning)

# Load and preprocess data
def load_and_preprocess_data(file_path):
    data = pd.read_csv(file_path)
    print(f"Initial dataset size: {data.shape}")
    
    data = data.drop_duplicates()
    print(f"After removing duplicates: {data.shape}")

    bmi_99th_percentile = np.percentile(data['BMI'], 99)
    data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
    print("BMI outliers capped at the 99th percentile.")

    data = data.fillna(data.median())
    print("Missing values filled with median values.")

    return data

# Data Preprocessing
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'
data = load_and_preprocess_data(file_path)

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA for dimensionality reduction
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# Visualize target distribution
plt.figure(figsize=(8, 6))
sns.countplot(x=y, palette='viridis')
plt.title('Target Distribution')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()
print(f"Target counts:\n{y.value_counts()}")

# Split data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Sample sizes
print(f"Training set size: {X_train.shape}")
print(f"Validation set size: {X_val.shape}")
print(f"Test set size: {X_test.shape}")

# Define Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Hybrid ML model': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier()), 
        ('gb', GradientBoostingClassifier()), 
        ('adb', AdaBoostClassifier())
    ], voting='soft'),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'Logistic Regression': LogisticRegression(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'LightGBM': LGBMClassifier()
}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Hybrid ML model': {'voting': ['hard', 'soft']},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging Classifier': {'n_estimators': [50, 100, 200]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred),
            'AUC': roc_auc_score(y_val, y_val_pred_proba)
        }

        # Test performance
        y_test_pred = best_model.predict(X_test)
        y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred),
            'AUC': roc_auc_score(y_test, y_test_pred_proba)
        }
        
        results[model_name] = {
            'Validation': val_metrics,
            'Test': test_metrics
        }
        best_models[model_name] = best_model

    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
for model_name, result in results.items():
    print(f"\nModel: {model_name}")
    print(f"Training Time: {times[model_name]:.2f} seconds")
    print("Validation Performance:")
    for metric, value in result['Validation'].items():
        print(f"  {metric}: {value:.4f}")
    print("Test Performance:")
    for metric, value in result['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Plot Confusion Matrices
for model_name, model in best_models.items():
    plt.figure(figsize=(12, 6))
    plt.suptitle(f'Confusion Matrices for {model_name}', fontsize=16)

    # Validation Confusion Matrix
    plt.subplot(1, 2, 1)
    ConfusionMatrixDisplay.from_estimator(model, X_val, y_val, ax=plt.gca(), cmap='Blues')
    plt.title('Validation Set')

    # Test Confusion Matrix
    plt.subplot(1, 2, 2)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=plt.gca(), cmap='Blues')
    plt.title('Test Set')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# Plot ROC Curves
plt.figure(figsize=(12, 8))
for model_name, model in best_models.items():
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    auc_score = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.4f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

# Plot training times
plt.figure(figsize=(10, 6))
sns.barplot(x=list(times.keys()), y=list(times.values()), palette='viridis')
plt.xticks(rotation=45, ha='right')
plt.xlabel('Models')
plt.ylabel('Training Time (seconds)')
plt.title('Training Time Comparison')
plt.show()

# Plot performance metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC']
for metric in metrics:
    val_scores = [results[model]['Validation'][metric] for model in results]
    test_scores = [results[model]['Test'][metric] for model in results]
    
    plt.figure(figsize=(14, 6))
    
    # Validation Scores
    plt.subplot(1, 2, 1)
    sns.barplot(x=list(results.keys()), y=val_scores, palette='viridis')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.title(f'Validation {metric} Comparison')
    
    # Test Scores
    plt.subplot(1, 2, 2)
    sns.barplot(x=list(results.keys()), y=test_scores, palette='viridis')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.title(f'Test {metric} Comparison')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


# In[22]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

# Configuration for improved visualizations
plt.style.use('seaborn-darkgrid')
sns.set_context('notebook', font_scale=1.2)
warnings.filterwarnings('ignore', category=FutureWarning)

# Load and preprocess data
def load_and_preprocess_data(file_path):
    data = pd.read_csv(file_path)
    print(f"Initial dataset size: {data.shape}")
    
    data = data.drop_duplicates()
    print(f"After removing duplicates: {data.shape}")

    bmi_99th_percentile = np.percentile(data['BMI'], 99)
    data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
    print("BMI outliers capped at the 99th percentile.")

    data = data.fillna(data.median())
    print("Missing values filled with median values.")

    return data

# Data Preprocessing
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'
data = load_and_preprocess_data(file_path)

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA for dimensionality reduction
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# Visualize target distribution
plt.figure(figsize=(8, 6))
sns.countplot(x=y, palette='viridis')
plt.title('Target Distribution')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()
print(f"Target counts:\n{y.value_counts()}")

# Split data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Sample sizes
print(f"Training set size: {X_train.shape}")
print(f"Validation set size: {X_val.shape}")
print(f"Test set size: {X_test.shape}")

# Define Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Hybrid ML model': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier()), 
        ('gb', GradientBoostingClassifier()), 
        ('adb', AdaBoostClassifier())
    ], voting='soft'),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'Logistic Regression': LogisticRegression(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'LightGBM': LGBMClassifier()
}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Hybrid ML model': {'voting': ['soft']},  # Voting 'soft' only to support predict_proba
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging Classifier': {'n_estimators': [50, 100, 200]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        if hasattr(best_model, "predict_proba"):
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            val_auc = roc_auc_score(y_val, y_val_pred_proba)
        else:
            val_auc = 'N/A'

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred),
            'AUC': val_auc
        }

        # Test performance
        y_test_pred = best_model.predict(X_test)
        if hasattr(best_model, "predict_proba"):
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            test_auc = roc_auc_score(y_test, y_test_pred_proba)
        else:
            test_auc = 'N/A'
        
        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred),
            'AUC': test_auc
        }
        
        results[model_name] = {
            'Validation': val_metrics,
            'Test': test_metrics
        }
        best_models[model_name] = best_model

    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
for model_name, result in results.items():
    print(f"\nModel: {model_name}")
    print(f"Training Time: {times[model_name]:.2f} seconds")
    print("Validation Performance:")
    for metric, value in result['Validation'].items():
        print(f"  {metric}: {value:.4f}")
    print("Test Performance:")
    for metric, value in result['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Plot Confusion Matrices
for model_name, model in best_models.items():
    plt.figure(figsize=(12, 6))
    plt.suptitle(f'Confusion Matrices for {model_name}', fontsize=16)

    # Validation Confusion Matrix
    plt.subplot(1, 2, 1)
    ConfusionMatrixDisplay.from_estimator(model, X_val, y_val, ax=plt.gca(), cmap='Blues')
    plt.title('Validation Set')

    # Test Confusion Matrix
    plt.subplot(1, 2, 2)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=plt.gca(), cmap='Blues')
    plt.title('Test Set')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# Plot ROC Curves
plt.figure(figsize=(14, 10))
plt.title('ROC Curves', fontsize=18)

for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_test_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

# Plot training times
plt.figure(figsize=(10, 6))
sns.barplot(x=list(times.keys()), y=list(times.values()), palette='viridis')
plt.xticks(rotation=45, ha='right')
plt.xlabel('Models')
plt.ylabel('Training Time (seconds)')
plt.title('Training Time Comparison')
plt.show()

# Plot performance metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC']
for metric in metrics:
    val_scores = [results[model]['Validation'][metric] for model in results]
    test_scores = [results[model]['Test'][metric] for model in results]
    
    plt.figure(figsize=(14, 6))
    
    # Validation Scores
    plt.subplot(1, 2, 1)
    sns.barplot(x=list(results.keys()), y=val_scores, palette='viridis')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.title(f'Validation {metric} Comparison')
    
    # Test Scores
    plt.subplot(1, 2, 2)
    sns.barplot(x=list(results.keys()), y=test_scores, palette='viridis')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.title(f'Test {metric} Comparison')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


# In[25]:


# Define Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Hybrid ML model': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier()), 
        ('gb', GradientBoostingClassifier()), 
        ('adb', AdaBoostClassifier())
    ], voting='soft'),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(),
    'Logistic Regression': LogisticRegression(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'LightGBM': LGBMClassifier()
}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Hybrid ML model': {'weights': [[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging Classifier': {'n_estimators': [50, 100, 200]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model

        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Training performance
        y_train_pred = best_model.predict(X_train)
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            val_metrics['AUC'] = 'N/A'

        # Test performance
        y_test_pred = best_model.predict(X_test)
        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
        else:
            test_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Training': train_metrics,
            'Validation': val_metrics,
            'Test': test_metrics
        }
        best_models[model_name] = best_model

    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
for model_name, result in results.items():
    print(f"\nModel: {model_name}")
    print(f"Training Time: {times[model_name]:.2f} seconds")
    print("Training Performance:")
    for metric, value in result['Training'].items():
        print(f"  {metric}: {value:.4f}")
    print("Validation Performance:")
    for metric, value in result['Validation'].items():
        print(f"  {metric}: {value:.4f}")
    print("Test Performance:")
    for metric, value in result['Test'].items():
        print(f"  {metric}: {value:.4f}")


# In[26]:


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial dataset size
print(f"Initial dataset size: {data.shape}")

# Data Preprocessing
## Handle duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
print("BMI outliers capped at the 99th percentile.")

## Handle missing values (fill with median)
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Preprocessed dataset size
print(f"Preprocessed dataset size: {data.shape}")

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'Extra Trees': ExtraTreesClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'Hybrid': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier()),
        ('gb', GradientBoostingClassifier()),
        ('adb', AdaBoostClassifier())
    ], voting='soft')
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging': {'n_estimators': [50, 100, 200]},
    'Extra Trees': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Training performance
        y_train_pred = best_model.predict(X_train)
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            val_metrics['AUC'] = 'N/A'

        # Test performance
        y_test_pred = best_model.predict(X_test)
        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
        else:
            test_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Training': train_metrics,
            'Validation': val_metrics,
            'Test': test_metrics
        }
        best_models[model_name] = best_model

    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
for model_name, result in results.items():
    print(f"\nModel: {model_name}")
    print(f"Training Time: {times[model_name]:.2f} seconds")
    print("Training Performance:")
    for metric, value in result['Training'].items():
        print(f"  {metric}: {value:.4f}")
    print("Validation Performance:")
    for metric, value in result['Validation'].items():
        print(f"  {metric}: {value:.4f}")
    print("Test Performance:")
    for metric, value in result['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Plot Confusion Matrices
for model_name, model in best_models.items():
    plt.figure(figsize=(12, 6))
    plt.suptitle(f'Confusion Matrices for {model_name}', fontsize=16)

    # Validation Confusion Matrix
    plt.subplot(1, 2, 1)
    ConfusionMatrixDisplay.from_estimator(model, X_val, y_val, ax=plt.gca(), cmap='Blues')
    plt.title('Validation Set')

    # Test Confusion Matrix
    plt.subplot(1, 2, 2)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=plt.gca(), cmap='Blues')
    plt.title('Test Set')

    plt.tight_layout()
    plt.show()

# Plot ROC Curves
plt.figure(figsize=(12, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_test_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
        auc_score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.4f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

# Plot training times
plt.figure(figsize=(10, 6))
sns.barplot(x=list(times.keys()), y=list(times.values()), palette='viridis')
plt.xticks(rotation=45, ha='right')
plt.xlabel('Models')
plt.ylabel('Training Time (seconds)')
plt.title('Training Time Comparison')
plt.show()

# Plot performance metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC']
for metric in metrics:
    val_scores = [results[model]['Validation'][metric] for model in results]
    test_scores = [results[model]['Test'][metric] for model in results]
    
    plt.figure(figsize=(14, 6))
    
    # Validation Scores
    plt.subplot(1, 2, 1)
    sns.barplot(x=list(results.keys()), y=val_scores, palette='viridis')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.title(f'Validation {metric} Comparison')
    
    # Test Scores
    plt.subplot(1, 2, 2)
    sns.barplot(x=list(results.keys()), y=test_scores, palette='viridis')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Models')
    plt.ylabel(metric)
    plt.title(f'Test {metric} Comparison')
    
    plt.tight_layout()
    plt.show()


# In[5]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
print("BMI outliers capped at the 99th percentile.")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Keras-based Neural Network Model
def create_keras_nn(optimizer='adam', dropout_rate=0.2):
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Define Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'Extra Trees': ExtraTreesClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=1000),
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression())
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging': {'n_estimators': [50, 100, 200]},
    'Extra Trees': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'K-Nearest Neighbors': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'Naive Bayes': {},
    'MLP': {'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)], 'alpha': [0.0001, 0.001, 0.01]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Training performance
        y_train_pred = best_model.predict(X_train)
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            val_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrix and ROC Curve
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
disp.plot()
plt.title(f'Confusion Matrix: {best_model_name}')
plt.show()

if 'AUC' in test_metrics and test_metrics['AUC'] != 'N/A':
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic: {best_model_name}')
    plt.legend(loc="lower right")
    plt.show()

print(f"Execution time per model:\n{times}")

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[6]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
print("BMI outliers capped at the 99th percentile.")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Keras-based Neural Network Model
def create_keras_nn(optimizer='adam', dropout_rate=0.2):
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Define Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'Extra Trees': ExtraTreesClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=1000),
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression())
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging': {'n_estimators': [50, 100, 200]},
    'Extra Trees': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'K-Nearest Neighbors': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'Naive Bayes': {},
    'MLP': {'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)], 'alpha': [0.0001, 0.001, 0.01]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=3, n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Training performance
        y_train_pred = best_model.predict(X_train)
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            val_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrix and ROC Curve for best model
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
disp.plot()
plt.title(f'Confusion Matrix: {best_model_name}')
plt.show()

if 'AUC' in test_metrics and test_metrics['AUC'] != 'N/A':
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic: {best_model_name}')
    plt.legend(loc="lower right")
    plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[7]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
print("BMI outliers capped at the 99th percentile.")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Keras-based Neural Network Model
def create_keras_nn(optimizer='adam', dropout_rate=0.2):
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Define Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'Extra Trees': ExtraTreesClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=1000),
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression())
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging': {'n_estimators': [50, 100, 200]},
    'Extra Trees': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'K-Nearest Neighbors': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'Naive Bayes': {},
    'MLP': {'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)], 'alpha': [0.0001, 0.001, 0.01]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=StratifiedKFold(5), n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Training performance
        y_train_pred = best_model.predict(X_train)
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            val_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrix and ROC Curve for best model
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
disp.plot()
plt.title(f'Confusion Matrix: {best_model_name}')
plt.show()

if 'AUC' in test_metrics and test_metrics['AUC'] != 'N/A':
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic: {best_model_name}')
    plt.legend(loc="lower right")
    plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[8]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
print("BMI outliers capped at the 99th percentile.")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

# Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'Extra Trees': ExtraTreesClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=1000),
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression())
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging': {'n_estimators': [50, 100, 200]},
    'Extra Trees': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'K-Nearest Neighbors': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'Naive Bayes': {},
    'MLP': {'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)], 'alpha': [0.0001, 0.001, 0.01]},
}

# Function to evaluate models
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test, resampling_techniques):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        for resampling_name, resampler in resampling_techniques.items():
            print(f"Evaluating {model_name} with {resampling_name}")
            start_time = time.time()
            
            pipeline = ImbPipeline(steps=[
                ('preprocessor', preprocessor),
                ('resampler', resampler),
                ('classifier', model)
            ])
            
            if model_name in param_grids:
                grid_search = GridSearchCV(estimator=pipeline, param_grid={'classifier__' + k: v for k, v in param_grids[model_name].items()}, cv=StratifiedKFold(5), n_jobs=-1, verbose=2)
                grid_search.fit(X_train, y_train)
                best_model = grid_search.best_estimator_
            else:
                pipeline.fit(X_train, y_train)
                best_model = pipeline
            
            end_time = time.time()
            elapsed_time = end_time - start_time
            times[f"{model_name} with {resampling_name}"] = elapsed_time
            
            # Training performance
            y_train_pred = best_model.predict(X_train)
            train_metrics = {
                'Accuracy': accuracy_score(y_train, y_train_pred),
                'Precision': precision_score(y_train, y_train_pred),
                'Recall': recall_score(y_train, y_train_pred),
                'F1-score': f1_score(y_train, y_train_pred)
            }
            if hasattr(best_model, "predict_proba"):
                y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
                train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            else:
                train_metrics['AUC'] = 'N/A'
            
            # Validation performance
            y_val_pred = best_model.predict(X_val)
            val_metrics = {
                'Accuracy': accuracy_score(y_val, y_val_pred),
                'Precision': precision_score(y_val, y_val_pred),
                'Recall': recall_score(y_val, y_val_pred),
                'F1-score': f1_score(y_val, y_val_pred)
            }
            if hasattr(best_model, "predict_proba"):
                y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
                val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            else:
                val_metrics['AUC'] = 'N/A'
            
            results[f"{model_name} with {resampling_name}"] = {
                'Training Metrics': train_metrics,
                'Validation Metrics': val_metrics,
                'Elapsed Time': elapsed_time
            }
            best_models[f"{model_name} with {resampling_name}"] = best_model
    
    return results, best_models, times

# Define resampling techniques
resampling_techniques = {
    'Original': None,
    'SMOTE': SMOTE(random_state=42),
    'Random OverSampling': RandomOverSampler(random_state=42),
    'Random UnderSampling': RandomUnderSampler(random_state=42)
}

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test, resampling_techniques)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrix and ROC Curve for best model
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
disp.plot()
plt.title(f'Confusion Matrix: {best_model_name}')
plt.show()

if 'AUC' in test_metrics and test_metrics['AUC'] != 'N/A':
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic: {best_model_name}')
    plt.legend(loc="lower right")
    plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[9]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

# Distribution of target variable
plt.figure(figsize=(8, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
print("BMI outliers capped at the 99th percentile.")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

# Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'Extra Trees': ExtraTreesClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=1000),
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression())
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging': {'n_estimators': [50, 100, 200]},
    'Extra Trees': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'K-Nearest Neighbors': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'Naive Bayes': {},
    'MLP': {'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)], 'alpha': [0.0001, 0.001, 0.01]},
}

# Function to evaluate models
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test, resampling_techniques):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        for resampling_name, resampler in resampling_techniques.items():
            print(f"Evaluating {model_name} with {resampling_name}")
            start_time = time.time()
            
            if resampler:
                pipeline = ImbPipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('resampler', resampler),
                    ('classifier', model)
                ])
            else:
                pipeline = Pipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('classifier', model)
                ])
            
            if model_name in param_grids:
                grid_search = GridSearchCV(estimator=pipeline, param_grid={'classifier__' + k: v for k, v in param_grids[model_name].items()}, cv=StratifiedKFold(5), n_jobs=-1, verbose=2)
                grid_search.fit(X_train, y_train)
                best_model = grid_search.best_estimator_
            else:
                pipeline.fit(X_train, y_train)
                best_model = pipeline
            
            end_time = time.time()
            elapsed_time = end_time - start_time
            times[f"{model_name} with {resampling_name}"] = elapsed_time
            
            # Training performance
            y_train_pred = best_model.predict(X_train)
            train_metrics = {
                'Accuracy': accuracy_score(y_train, y_train_pred),
                'Precision': precision_score(y_train, y_train_pred),
                'Recall': recall_score(y_train, y_train_pred),
                'F1-score': f1_score(y_train, y_train_pred)
            }
            if hasattr(best_model, "predict_proba"):
                y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
                train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            else:
                train_metrics['AUC'] = 'N/A'
            
            # Validation performance
            y_val_pred = best_model.predict(X_val)
            val_metrics = {
                'Accuracy': accuracy_score(y_val, y_val_pred),
                'Precision': precision_score(y_val, y_val_pred),
                'Recall': recall_score(y_val, y_val_pred),
                'F1-score': f1_score(y_val, y_val_pred)
            }
            if hasattr(best_model, "predict_proba"):
                y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
                val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            else:
                val_metrics['AUC'] = 'N/A'
            
            results[f"{model_name} with {resampling_name}"] = {
                'Training Metrics': train_metrics,
                'Validation Metrics': val_metrics,
                'Elapsed Time': elapsed_time
            }
            best_models[f"{model_name} with {resampling_name}"] = best_model
    
    return results, best_models, times

# Define resampling techniques
resampling_techniques = {
    'Original': None,
    'SMOTE': SMOTE(random_state=42),
    'Random OverSampling': RandomOverSampler(random_state=42),
    'Random UnderSampling': RandomUnderSampler(random_state=42)
}

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test, resampling_techniques)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrix and ROC Curve for best model
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
disp.plot()
plt.title(f'Confusion Matrix: {best_model_name}')
plt.show()

if 'AUC' in test_metrics and test_metrics['AUC'] != 'N/A':
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic: {best_model_name}')
    plt.legend(loc="lower right")
    plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[13]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'  # Path to your uploaded file
df = pd.read_csv(file_path)

# Check dataset size
print(f"Dataset contains {df.shape[0]} records.")

# Display the first few rows and the column types
print("Data sample:")
print(df.head())
print("\nColumn types:")
print(df.dtypes)

# Identify continuous numeric features
# We assume continuous numeric features are of type 'float64' or 'int64'
numeric_features = df.select_dtypes(include=['float64', 'int64']).columns

# Display summary statistics for continuous numeric features
summary_statistics = df[numeric_features].describe().transpose()
print("\nSummary Statistics for Continuous Numeric Features:")
print(summary_statistics)

# Visualize summary statistics
fig, axs = plt.subplots(1, len(numeric_features), figsize=(5 * len(numeric_features), 5))
if len(numeric_features) == 1:
    axs = [axs]  # Ensure axs is iterable even if there's only one feature

for i, feature in enumerate(numeric_features):
    sns.boxplot(x=df[feature], ax=axs[i])
    axs[i].set_title(f'Boxplot of {feature.capitalize()}')
    axs[i].set_xlabel(feature.capitalize())
plt.tight_layout()
plt.show()

# Show correlation matrix
correlation_matrix = df[numeric_features].corr()
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix for Continuous Numeric Features')
plt.show()


# In[16]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'  # Update to your file path
df = pd.read_csv(file_path)

# Features to analyze
features = ['age', 'BMI', 'cholesterol', 'gluc']

# Verify the presence of these features in the dataset
missing_features = [feature for feature in features if feature not in df.columns]
if missing_features:
    raise ValueError(f"Missing expected features in dataset: {missing_features}")

# Convert to proper numeric types if needed
for feature in features:
    df[feature] = pd.to_numeric(df[feature], errors='coerce')

# Summary statistics for the specified features
summary_statistics = df[features].describe().transpose()
print("\nSummary Statistics for Selected Features:")
print(summary_statistics)

# Visualize boxplots for the specified features
fig, axs = plt.subplots(1, len(features), figsize=(5 * len(features), 5))
if len(features) == 1:
    axs = [axs]  # Ensure axs is iterable even if there's only one feature

for i, feature in enumerate(features):
    sns.boxplot(x=df[feature], ax=axs[i])
    axs[i].set_title(f'Boxplot of {feature}')
    axs[i].set_xlabel(feature)
plt.tight_layout()
plt.show()

# Visualize correlation matrix
correlation_matrix = df[features].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix for Selected Features')
plt.show()


# In[17]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k6.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

# Distribution of target variable
plt.figure(figsize=(8, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

# Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
print("BMI outliers capped at the 99th percentile.")

# Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

# Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'Extra Trees': ExtraTreesClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=1000),
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression())
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging': {'n_estimators': [50, 100, 200]},
    'Extra Trees': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'K-Nearest Neighbors': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'Naive Bayes': {},
    'MLP': {'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)], 'alpha': [0.0001, 0.001, 0.01]},
}

# Function to evaluate models
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test, resampling_techniques):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        for resampling_name, resampler in resampling_techniques.items():
            print(f"Evaluating {model_name} with {resampling_name}")
            start_time = time.time()
            
            if resampler:
                pipeline = ImbPipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('resampler', resampler),
                    ('classifier', model)
                ])
            else:
                pipeline = Pipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('classifier', model)
                ])
            
            if model_name in param_grids:
                grid_search = GridSearchCV(estimator=pipeline, param_grid={'classifier__' + k: v for k, v in param_grids[model_name].items()}, cv=StratifiedKFold(5), n_jobs=-1, verbose=2)
                grid_search.fit(X_train, y_train)
                best_model = grid_search.best_estimator_
            else:
                pipeline.fit(X_train, y_train)
                best_model = pipeline
            
            end_time = time.time()
            elapsed_time = end_time - start_time
            times[f"{model_name} with {resampling_name}"] = elapsed_time
            
            # Training performance
            y_train_pred = best_model.predict(X_train)
            train_metrics = {
                'Accuracy': accuracy_score(y_train, y_train_pred),
                'Precision': precision_score(y_train, y_train_pred),
                'Recall': recall_score(y_train, y_train_pred),
                'F1-score': f1_score(y_train, y_train_pred)
            }
            if hasattr(best_model, "predict_proba"):
                y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
                train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            else:
                train_metrics['AUC'] = 'N/A'
            
            # Validation performance
            y_val_pred = best_model.predict(X_val)
            val_metrics = {
                'Accuracy': accuracy_score(y_val, y_val_pred),
                'Precision': precision_score(y_val, y_val_pred),
                'Recall': recall_score(y_val, y_val_pred),
                'F1-score': f1_score(y_val, y_val_pred)
            }
            if hasattr(best_model, "predict_proba"):
                y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
                val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            else:
                val_metrics['AUC'] = 'N/A'
            
            # Testing performance
            y_test_pred = best_model.predict(X_test)
            test_metrics = {
                'Accuracy': accuracy_score(y_test, y_test_pred),
                'Precision': precision_score(y_test, y_test_pred),
                'Recall': recall_score(y_test, y_test_pred),
                'F1-score': f1_score(y_test, y_test_pred)
            }
            if hasattr(best_model, "predict_proba"):
                y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
                test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
            else:
                test_metrics['AUC'] = 'N/A'
            
            # Store results
            results[f"{model_name} with {resampling_name}"] = {
                'Training': train_metrics,
                'Validation': val_metrics,
                'Testing': test_metrics
            }
            
            # Save best model
            best_models[f"{model_name} with {resampling_name}"] = best_model
    
    return results, best_models, times

# Resampling techniques
resampling_techniques = {
    'Original': None,
    'SMOTE': SMOTE(random_state=42),
    'Random Oversampling': RandomOverSampler(random_state=42),
    'Random Undersampling': RandomUnderSampler(random_state=42)
}

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test, resampling_techniques)

# Convert results to DataFrame
results_df = pd.DataFrame()
for key, metrics in results.items():
    for phase, phase_metrics in metrics.items():
        temp_df = pd.DataFrame(phase_metrics, index=[key])
        temp_df['Phase'] = phase
        results_df = pd.concat([results_df, temp_df])

results_df = results_df.reset_index().rename(columns={'index': 'Model_Resampling'})
results_df = results_df[['Model_Resampling', 'Phase', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC']]
print(results_df)

# Save results
results_df.to_csv('model_evaluation_results.csv', index=False)
print("Results saved to model_evaluation_results.csv")

# Plotting
for resampling_name in resampling_techniques.keys():
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle(f'Confusion Matrices for Models with {resampling_name}', fontsize=20)
    
    for ax, (model_name, best_model) in zip(axes.flatten(), best_models.items()):
        if resampling_name not in model_name:
            continue
        cm = confusion_matrix(y_test, best_model.predict(X_test))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
        disp.plot(ax=ax)
        ax.set_title(model_name)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.show()

# ROC Curves
for resampling_name in resampling_techniques.keys():
    plt.figure(figsize=(12, 8))
    plt.title(f'ROC Curves for Models with {resampling_name}', fontsize=16)
    
    for model_name, best_model in best_models.items():
        if resampling_name not in model_name:
            continue
        if hasattr(best_model, "predict_proba"):
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.show()

# Output time metrics
times_df = pd.DataFrame.from_dict(times, orient='index', columns=['Training Time (s)'])
print(times_df)


# In[19]:


pip install scikeras


# In[20]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

# Distribution of target variable
plt.figure(figsize=(8, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

# Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
print("BMI outliers capped at the 99th percentile.")

# Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

# Neural Network Model
def create_nn_model():
    model = Sequential()
    model.add(Dense(32, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'Extra Trees': ExtraTreesClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'Neural Network': KerasClassifier(model=create_nn_model, epochs=10, batch_size=32, verbose=0),
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression())
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'Bagging': {'n_estimators': [50, 100, 200]},
    'Extra Trees': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'K-Nearest Neighbors': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']},
    'Naive Bayes': {},
}

# Function to evaluate models
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test, resampling_techniques):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        for resampling_name, resampler in resampling_techniques.items():
            print(f"Evaluating {model_name} with {resampling_name}")
            start_time = time.time()
            
            if resampler:
                pipeline = ImbPipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('resampler', resampler),
                    ('classifier', model)
                ])
            else:
                pipeline = Pipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('classifier', model)
                ])
            
            if model_name in param_grids:
                grid_search = GridSearchCV(estimator=pipeline, param_grid={'classifier__' + k: v for k, v in param_grids[model_name].items()}, cv=StratifiedKFold(5), n_jobs=-1, verbose=2)
                grid_search.fit(X_train, y_train)
                best_model = grid_search.best_estimator_
            else:
                pipeline.fit(X_train, y_train)
                best_model = pipeline
            
            end_time = time.time()
            elapsed_time = end_time - start_time
            times[f"{model_name} with {resampling_name}"] = elapsed_time
            
            # Training performance
            y_train_pred = best_model.predict(X_train)
            train_metrics = {
                'Accuracy': accuracy_score(y_train, y_train_pred),
                'Precision': precision_score(y_train, y_train_pred),
                'Recall': recall_score(y_train, y_train_pred),
                'F1-score': f1_score(y_train, y_train_pred)
            }
            if hasattr(best_model, "predict_proba"):
                y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
                train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            else:
                train_metrics['AUC'] = 'N/A'
            
            # Validation performance
            y_val_pred = best_model.predict(X_val)
            val_metrics = {
                'Accuracy': accuracy_score(y_val, y_val_pred),
                'Precision': precision_score(y_val, y_val_pred),
                'Recall': recall_score(y_val, y_val_pred),
                'F1-score': f1_score(y_val, y_val_pred)
            }
            if hasattr(best_model, "predict_proba"):
                y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
                val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            else:
                val_metrics['AUC'] = 'N/A'
            
            # Testing performance
            y_test_pred = best_model.predict(X_test)
            test_metrics = {
                'Accuracy': accuracy_score(y_test, y_test_pred),
                'Precision': precision_score(y_test, y_test_pred),
                'Recall': recall_score(y_test, y_test_pred),
                'F1-score': f1_score(y_test, y_test_pred)
            }
            if hasattr(best_model, "predict_proba"):
                y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
                test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
            else:
                test_metrics['AUC'] = 'N/A'
            
            # Store results
            results[f"{model_name} with {resampling_name}"] = {
                'Training': train_metrics,
                'Validation': val_metrics,
                'Testing': test_metrics
            }
            
            # Save best model
            best_models[f"{model_name} with {resampling_name}"] = best_model
    
    return results, best_models, times

# Resampling techniques
resampling_techniques = {
    'Original': None,
    'SMOTE': SMOTE(random_state=42),
    'Random Oversampling': RandomOverSampler(random_state=42)
}

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test, resampling_techniques)

# Convert results to DataFrame
results_df = pd.DataFrame()
for key, metrics in results.items():
    for phase, phase_metrics in metrics.items():
        temp_df = pd.DataFrame(phase_metrics, index=[key])
        temp_df['Phase'] = phase
        results_df = pd.concat([results_df, temp_df])

results_df = results_df.reset_index().rename(columns={'index': 'Model_Resampling'})
results_df = results_df[['Model_Resampling', 'Phase', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC']]
print(results_df)

# Save results
results_df.to_csv('model_evaluation_results.csv', index=False)
print("Results saved to model_evaluation_results.csv")

# Plotting
for resampling_name in resampling_techniques.keys():
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle(f'Confusion Matrices for Models with {resampling_name}', fontsize=20)
    
    for ax, (model_name, best_model) in zip(axes.flatten(), best_models.items()):
        if resampling_name not in model_name:
            continue
        cm = confusion_matrix(y_test, best_model.predict(X_test))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
        disp.plot(ax=ax)
        ax.set_title(model_name)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.show()

# ROC Curves
for resampling_name in resampling_techniques.keys():
    plt.figure(figsize=(12, 8))
    plt.title(f'ROC Curves for Models with {resampling_name}', fontsize=16)
    
    for model_name, best_model in best_models.items():
        if resampling_name not in model_name:
            continue
        if hasattr(best_model, "predict_proba"):
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.show()

# Output time metrics
times_df = pd.DataFrame.from_dict(times, orient='index', columns=['Training Time (s)'])
print(times_df)


# In[21]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from scikeras.wrappers import KerasClassifier

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Clean BMI outliers
bmi_99th_percentile = np.percentile(data['BMI'], 99)
data['BMI'] = np.where(data['BMI'] > bmi_99th_percentile, bmi_99th_percentile, data['BMI'])
print("BMI outliers capped at the 99th percentile.")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Keras-based Neural Network Model
def create_keras_nn(optimizer='adam', dropout_rate=0.2):
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Define Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=1000),
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression())
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Naive Bayes': {},
    'MLP': {'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)], 'alpha': [0.0001, 0.001, 0.01]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        if model_name in ['K-Nearest Neighbors', 'Extra Trees', 'Bagging']:
            continue  # Skip specified models
        
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=StratifiedKFold(5), n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Training performance
        y_train_pred = best_model.predict(X_train)
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            val_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
for model_name, model in best_models.items():
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    disp.plot()
    plt.title(f'Confusion Matrix: {model_name}')
    plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[22]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from scikeras.wrappers import KerasClassifier

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
from scipy import stats

z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Keras-based Neural Network Model
def create_keras_nn(optimizer='adam', dropout_rate=0.2):
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Define Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=1000),
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression())
}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Naive Bayes': {},
    'MLP': {'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)], 'alpha': [0.0001, 0.001, 0.01]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in models.items():
        if model_name in ['K-Nearest Neighbors', 'Extra Trees', 'Bagging']:
            continue  # Skip specified models
        
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=StratifiedKFold(5), n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Training performance
        y_train_pred = best_model.predict(X_train)
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            val_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, (model_name, model) in zip(axes, list(best_models.items())[:4]):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[23]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from scikeras.wrappers import KerasClassifier

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
from scipy import stats

z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Keras-based Neural Network Model
def create_keras_nn(optimizer='adam', dropout_rate=0.2):
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Define Base Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'Naive Bayes': GaussianNB(),
    'MLP': MLPClassifier(max_iter=1000),
}

# Define Meta-Classifiers
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression())
}

# Combine Models and Meta-Classifiers
all_models = {**models, **meta_classifiers}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Naive Bayes': {},
    'MLP': {'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)], 'alpha': [0.0001, 0.001, 0.01]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(estimator=model, param_grid=param_grids[model_name], cv=StratifiedKFold(5), n_jobs=-1, verbose=2)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            model.fit(X_train, y_train)
            best_model = model
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        times[model_name] = elapsed_time
        
        # Training performance
        y_train_pred = best_model.predict(X_train)
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
        
        # Validation performance
        y_val_pred = best_model.predict(X_val)
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        if hasattr(best_model, "predict_proba"):
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            val_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time (s)': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, (model_name, model) in zip(axes, list(best_models.items())[:4]):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[26]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from scikeras.wrappers import KerasClassifier

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
from scipy import stats

z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Keras-based Neural Network Model
def create_keras_nn(optimizer='adam', dropout_rate=0.2):
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Define Base Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'MLP': MLPClassifier(max_iter=1000),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers with DOWA
from sklearn.base import ClassifierMixin
from sklearn.utils.metaestimators import _BaseComposition

class DOWA(ClassifierMixin, _BaseComposition):
    def __init__(self, estimators, final_estimator=None, weights=None):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.weights = weights

    def fit(self, X, y):
        self.estimators_ = [(name, est.fit(X, y)) for name, est in self.estimators]
        if self.final_estimator:
            self.final_estimator_ = self.final_estimator.fit(X, y)
        return self

    def predict(self, X):
        predictions = np.asarray([est.predict(X) for _, est in self.estimators_])
        if self.weights:
            weighted_sum = np.average(predictions, axis=0, weights=self.weights)
            return (weighted_sum >= 0.5).astype(int)
        else:
            return np.round(np.mean(predictions, axis=0)).astype(int)

meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression()),
    'DOWA Classifier': DOWA(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], weights=[0.4, 0.3, 0.3])
}

# Combine Models and Meta-Classifiers
all_models = {**models, **meta_classifiers}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'MLP': {'hidden_layer_sizes': [(50, 50), (100, 50), (100, 100)], 'alpha': [0.0001, 0.001, 0.01]},
    'HistGradientBoosting': {'max_iter': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_auc = roc_auc_score(y_test, y_test_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
            val_metrics['AUC'] = 'N/A'
            test_auc = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time (s)': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Ensure numeric values for AUC and F1-score columns
val_metrics_df = val_metrics_df.apply(pd.to_numeric, errors='coerce')

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
n_models = len(best_models)
n_rows = (n_models // 4) + (1 if n_models % 4 else 0)

fig, axes = plt.subplots(n_rows, 4, figsize=(20, n_rows * 5))
axes = axes.flatten()

for ax, (model_name, model) in zip(axes, best_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

for i in range(len(best_models), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[28]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, HistGradientBoostingClassifier, BaggingClassifier
from xgboost import XGBClassifier, XGBRFClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
from scipy import stats

z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=LogisticRegression()),
    'Bagging Classifier': BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, random_state=42),
    'XGBRF Classifier': XGBRFClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')
}

# Combine Models and Meta-Classifiers
all_models = {**models, **meta_classifiers}

# Grids for hyperparameter tuning
param_grids = {
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]},
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'HistGradientBoosting': {'max_iter': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_auc = roc_auc_score(y_test, y_test_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
            val_metrics['AUC'] = 'N/A'
            test_auc = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time (s)': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Ensure numeric values for AUC and F1-score columns
val_metrics_df = val_metrics_df.apply(pd.to_numeric, errors='coerce')

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
n_models = len(best_models)
n_rows = (n_models // 4) + (1 if n_models % 4 else 0)

fig, axes = plt.subplots(n_rows, 4, figsize=(20, n_rows * 5))
axes = axes.flatten()

for ax, (model_name, model) in zip(axes, best_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

for i in range(len(best_models), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[29]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier, XGBRFClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
from scipy import stats

z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=RandomForestClassifier(n_estimators=100)),
    'XGBRF Classifier': XGBRFClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')
}

# Combine Models and Meta-Classifiers
all_models = {**models, **meta_classifiers}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'HistGradientBoosting': {'max_iter': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_auc = roc_auc_score(y_test, y_test_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
            val_metrics['AUC'] = 'N/A'
            test_auc = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time (s)': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Ensure numeric values for AUC and F1-score columns
val_metrics_df = val_metrics_df.apply(pd.to_numeric, errors='coerce')

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
n_models = len(best_models)
n_rows = (n_models // 4) + (1 if n_models % 4 else 0)

fig, axes = plt.subplots(n_rows, 4, figsize=(20, n_rows * 5))
axes = axes.flatten()

for ax, (model_name, model) in zip(axes, best_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

for i in range(len(best_models), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[30]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier, XGBRFClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
from scipy import stats

z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Combine Models and Meta-Classifiers
all_models = {**models, **meta_classifiers}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'HistGradientBoosting': {'max_iter': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_auc = roc_auc_score(y_test, y_test_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
            val_metrics['AUC'] = 'N/A'
            test_auc = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time (s)': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Ensure numeric values for AUC and F1-score columns
val_metrics_df = val_metrics_df.apply(pd.to_numeric, errors='coerce')

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
n_models = len(best_models)
n_rows = (n_models // 4) + (1 if n_models % 4 else 0)

fig, axes = plt.subplots(n_rows, 4, figsize=(20, n_rows * 5))
axes = axes.flatten()

for ax, (model_name, model) in zip(axes, best_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

for i in range(len(best_models), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[34]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from scipy import stats

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# SMOTE for balancing the dataset
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Combine Models and Meta-Classifiers
all_models = {**models, **meta_classifiers}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'HistGradientBoosting': {'max_iter': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_auc = roc_auc_score(y_test, y_test_pred_proba)
        else:
            train_metrics['AUC'] = 'N/A'
            val_metrics['AUC'] = 'N/A'
            test_auc = 'N/A'
        
        results[model_name] = {
            'Training Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time (s)': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train_smote.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Ensure numeric values for AUC and F1-score columns
val_metrics_df = val_metrics_df.apply(pd.to_numeric, errors='coerce')

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
n_models = len(best_models)
n_rows = (n_models // 4) + (1 if n_models % 4 else 0)

fig, axes = plt.subplots(n_rows, 4, figsize=(20, n_rows * 5))
axes = axes.flatten()

for ax, (model_name, model) in zip(axes, best_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

for i in range(len(best_models), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[37]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from scipy import stats

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# SMOTE for balancing the training dataset
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'HistGradientBoosting': HistGradientBoostingClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models (Example with RF and LGBM)
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier())
}

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'HistGradientBoosting': {'max_iter': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Bagging Classifier': {'n_estimators': [50, 100, 200]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            train_metrics['AUC'] = val_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Train Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time (s)': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train_smote.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Ensure numeric values for AUC and F1-score columns
val_metrics_df = val_metrics_df.apply(pd.to_numeric, errors='coerce')

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
n_models = len(best_models)
n_rows = (n_models // 4) + (1 if n_models % 4 else 0)

fig, axes = plt.subplots(n_rows, 4, figsize=(20, n_rows * 5))
axes = axes.flatten()

for ax, (model_name, model) in zip(axes, best_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

for i in range(len(best_models), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[38]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from scipy import stats

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# SMOTE for balancing the training dataset
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'HistGradientBoosting': HistGradientBoostingClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models (Examples)
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'HistGradientBoosting': {'max_iter': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            train_metrics['AUC'] = val_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Train Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time (s)': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train_smote.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Ensure numeric values for AUC and F1-score columns
val_metrics_df = val_metrics_df.apply(pd.to_numeric, errors='coerce')

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
n_models = len(best_models)
n_rows = (n_models // 4) + (1 if n_models % 4 else 0)

fig, axes = plt.subplots(n_rows, 4, figsize=(20, n_rows * 5))
axes = axes.flatten()

for ax, (model_name, model) in zip(axes, best_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

for i in range(len(best_models), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[39]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from scipy import stats

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'HistGradientBoosting': HistGradientBoostingClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'HistGradientBoosting': {'max_iter': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    
    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            train_metrics['AUC'] = val_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Train Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time (s)': elapsed_time
        }
        best_models[model_name] = best_model
    
    return results, best_models, times

# Evaluate models
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Ensure numeric values for AUC and F1-score columns
val_metrics_df = val_metrics_df.apply(pd.to_numeric, errors='coerce')

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
n_models = len(best_models)
n_rows = (n_models // 4) + (1 if n_models % 4 else 0)

fig, axes = plt.subplots(n_rows, 4, figsize=(20, n_rows * 5))
axes = axes.flatten()

for ax, (model_name, model) in zip(axes, best_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

for i in range(len(best_models), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()


# In[40]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from scipy import stats

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())  # MinMaxScaler can be used alternatively
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'HistGradientBoosting': HistGradientBoostingClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'HistGradientBoosting': {'max_iter': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10, 100]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with underfitting and overfitting checks
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            train_metrics['AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['AUC'] = roc_auc_score(y_val, y_val_pred_proba)
        else:
            train_metrics['AUC'] = val_metrics['AUC'] = 'N/A'
        
        results[model_name] = {
            'Train Metrics': train_metrics,
            'Validation Metrics': val_metrics,
            'Elapsed Time (s)': elapsed_time
        }
        best_models[model_name] = best_model

        # Overfitting/Underfitting check
        over_under_fit_status = {
            'Model': model_name,
            'Overfitting': train_metrics['F1-score'] > val_metrics['F1-score'] * 1.2,
            'Underfitting': train_metrics['F1-score'] < val_metrics['F1-score'] * 0.8
        }
        over_under_fitting.append(over_under_fit_status)

    return results, best_models, times, over_under_fitting

# Evaluate models
results, best_models, times, over_under_fitting = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
results_df = pd.DataFrame(results).T
results_df = results_df.applymap(lambda x: x if isinstance(x, dict) else f"{x:.4f}")
print("Evaluation Results:")
print(results_df)

# Sample size visualization
sizes = [X_train.shape[0], X_val.shape[0], X_test.shape[0]]
labels = ['Training Set', 'Validation Set', 'Test Set']
plt.figure(figsize=(10, 6))
plt.bar(labels, sizes, color=['blue', 'orange', 'green'])
plt.title('Sample Sizes for Training, Validation, and Test Sets')
plt.xlabel('Dataset')
plt.ylabel('Number of Samples')
plt.show()

# Extracting Validation Metrics
val_metrics_df = pd.DataFrame([results[model]['Validation Metrics'] for model in results]).T
val_metrics_df.columns = results.keys()

# Ensure numeric values for AUC and F1-score columns
val_metrics_df = val_metrics_df.apply(pd.to_numeric, errors='coerce')

# Testing the best model on the test set
best_model_name = val_metrics_df.loc['AUC'].idxmax() if 'AUC' in val_metrics_df.index else val_metrics_df.loc['F1-score'].idxmax()
best_model = best_models[best_model_name]
print(f"Best Model: {best_model_name}")

y_test_pred = best_model.predict(X_test)
test_metrics = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'F1-score': f1_score(y_test, y_test_pred)
}
if hasattr(best_model, "predict_proba"):
    y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics['AUC'] = roc_auc_score(y_test, y_test_pred_proba)
else:
    test_metrics['AUC'] = 'N/A'

print("Test Metrics:")
print(test_metrics)

# Confusion Matrices for all models
n_models = len(best_models)
n_rows = (n_models // 4) + (1 if n_models % 4 else 0)

fig, axes = plt.subplots(n_rows, 4, figsize=(20, n_rows * 5))
axes = axes.flatten()

for ax, (model_name, model) in zip(axes, best_models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    ax.title.set_text(f'{model_name} Confusion Matrix')

for i in range(len(best_models), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

# ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in best_models.items():
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curves')
plt.legend(loc='lower right')
plt.show()

print(f"Execution time per model:\n{times}")

# Pie Chart for Model Execution Times
plt.figure(figsize=(10, 8))
plt.pie(times.values(), labels=times.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Paired"))
plt.title('Execution Time Distribution per Model')
plt.axis('equal')
plt.show()

# Visualization of validation metrics for comparison
val_metrics_transposed = val_metrics_df.T
val_metrics_transposed.plot(kind='bar', figsize=(15, 8))
plt.title('Comparison of Validation Metrics')
plt.ylabel('Score')
plt.xlabel('Model')
plt.xticks(rotation=45)
plt.legend(loc='best')
plt.show()

# Overfitting and underfitting visualization
over_under_df = pd.DataFrame(over_under_fitting)
fig, axes = plt.subplots(n_rows, 4, figsize=(20, n_rows * 5))
axes = axes.flatten()

for ax, (index, row) in zip(axes, over_under_df.iterrows()):
    ax.bar(['Overfitting', 'Underfitting'], [row['Overfitting'], row['Underfitting']], color=['red', 'blue'])
    ax.set_title(row['Model'])
    ax.set_ylim(0, 1)
    ax.set_ylabel('Status (0 or 1)')

for i in range(len(over_under_fitting), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()


# In[50]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from scikeras.wrappers import KerasClassifier
from scipy import stats

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0)

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with underfitting and overfitting checks
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            
            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {val_metrics["ROC AUC"]:.2f})')
        
        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model
        
        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")
        
        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

results, best_models, times, over_under_fitting = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Print summary results
print("\nSummary Results:")
for model_name, metrics in results.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

plt.figure(figsize=(14, 7))
plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
plt.xticks(rotation=90)
plt.title('Model Performance (Train vs Validation F1)')
plt.xlabel('Model')
plt.ylabel('F1 Score')
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(14, 7))
plt.bar(over_under_df['Model'], over_under_df['Difference'])
plt.xticks(rotation=90)
plt.title('Difference between Train and Validation F1 Score')
plt.xlabel('Model')
plt.ylabel('Difference in F1 Score')
plt.grid()
plt.show()

# Confusion Matrices for All Models
models_per_row = 5
n_models = len(all_models)
n_rows = (n_models + models_per_row - 1) // models_per_row

plt.figure(figsize=(20, 4 * n_rows))
for i, (model_name, model) in enumerate(all_models.items()):
    y_test_pred = best_models[model_name].predict(X_test)
    conf_matrix = confusion_matrix(y_test, y_test_pred)
    plt.subplot(n_rows, models_per_row, i + 1)
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
    disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
    plt.title(model_name)
plt.tight_layout()
plt.show()


# In[52]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from scikeras.wrappers import KerasClassifier
from scipy import stats
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply imbalance techniques
## SMOTE (Oversampling)
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

## Random Under Sampling
rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)

# Display class distributions after imbalance techniques
def plot_class_distribution(y, title):
    plt.figure(figsize=(6, 4))
    sns.histplot(y, kde=False, bins=2)
    plt.title(title)
    plt.xlabel('Cardio')
    plt.ylabel('Count')
    plt.show()

plot_class_distribution(y_train_smote, 'Class Distribution after SMOTE')
plot_class_distribution(y_train_rus, 'Class Distribution after Random Under Sampling')

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# Add one more ensemble model
meta_classifiers['Bagging Classifier'] = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=50, random_state=42)

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0)

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with underfitting and overfitting checks
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid = GridSearchCV(model, param_grids[model_name], cv=3, scoring='f1', n_jobs=-1)
            grid.fit(X_train, y_train)
            best_model = grid.best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            
            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {val_metrics["ROC AUC"]:.2f})')
        
        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model
        
        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")
        
        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)
results_rus, best_models_rus, times_rus, over_under_fitting_rus = evaluate_models(X_train_rus, X_val, X_test, y_train_rus, y_val, y_test)

# Print summary results
print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

print("\nSummary Results (Random Under Sampling):")
for model_name, metrics in results_rus.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_smote, 'SMOTE')
plot_over_under_fitting(over_under_fitting_rus, 'Random Under Sampling')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_smote, X_test, y_test, 'SMOTE')
plot_confusion_matrices(best_models_rus, X_test, y_test, 'Random Under Sampling')


# In[53]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from scikeras.wrappers import KerasClassifier
from scipy import stats
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply imbalance techniques
## SMOTE (Oversampling)
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

## Random Under Sampling
rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)

# Display class distributions after imbalance techniques
def plot_class_distribution(y, title):
    plt.figure(figsize=(6, 4))
    sns.histplot(y, kde=False, bins=2)
    plt.title(title)
    plt.xlabel('Cardio')
    plt.ylabel('Count')
    plt.show()

plot_class_distribution(y_train_smote, 'Class Distribution after SMOTE')
plot_class_distribution(y_train_rus, 'Class Distribution after Random Under Sampling')

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier()),
    'Hybrid KNN+ExtraTrees': StackingClassifier(estimators=[
        ('knn', KNeighborsClassifier()),
        ('extra_trees', ExtraTreesClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier())
}

# Add one more ensemble model
meta_classifiers['Bagging Classifier'] = BaggingClassifier(estimator=ExtraTreesClassifier(), n_estimators=50, random_state=42)

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0)

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with underfitting and overfitting checks
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()
        
        if model_name in param_grids:
            grid = GridSearchCV(model, param_grids[model_name], cv=3, scoring='f1', n_jobs=-1)
            grid.fit(X_train, y_train)
            best_model = grid.best_estimator_
        else:
            best_model = model.fit(X_train, y_train)
        
        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time
        
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        
        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }
        
        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }
        
        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            
            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {val_metrics["ROC AUC"]:.2f})')
        
        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model
        
        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")
        
        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)
results_rus, best_models_rus, times_rus, over_under_fitting_rus = evaluate_models(X_train_rus, X_val, X_test, y_train_rus, y_val, y_test)

# Print summary results
print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

print("\nSummary Results (Random Under Sampling):")
for model_name, metrics in results_rus.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_smote, 'SMOTE')
plot_over_under_fitting(over_under_fitting_rus, 'Random Under Sampling')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_smote, X_test, y_test, 'SMOTE')
plot_confusion_matrices(best_models_rus, X_test, y_test, 'Random Under Sampling')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times_smote, 'SMOTE')
plot_training_times(times_rus, 'Random Under Sampling')


# In[56]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0)

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation with SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Evaluation with Random Under Sampling
rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)

results_rus, best_models_rus, times_rus, over_under_fitting_rus = evaluate_models_cv(X_train_rus, X_val, X_test, y_train_rus, y_val, y_test)

# Print summary results
print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

print("\nSummary Results (Random Under Sampling):")
for model_name, metrics in results_rus.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_smote, 'SMOTE')
plot_over_under_fitting(over_under_fitting_rus, 'Random Under Sampling')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_smote, X_test, y_test, 'SMOTE')
plot_confusion_matrices(best_models_rus, X_test, y_test, 'Random Under Sampling')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times_smote, 'SMOTE')
plot_training_times(times_rus, 'Random Under Sampling')


# In[59]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from scikeras.wrappers import KerasClassifier
from scipy import stats

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier()),
    'Hybrid Bagging': BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, random_state=42)  # Updated parameter name
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0)

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation, underfitting and overfitting checks
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []
    cv = StratifiedKFold(n_splits=5)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
        else:
            y_train_pred_proba = best_model.decision_function(X_train)
            y_val_pred_proba = best_model.decision_function(X_val)
            y_test_pred_proba = best_model.decision_function(X_test)

        train_auc = roc_auc_score(y_train, y_train_pred_proba)
        val_auc = roc_auc_score(y_val, y_val_pred_proba)
        fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (area = {roc_auc:.2f})')

        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred),
            'ROC AUC': roc_auc
        }

        if model_name not in results:
            results[model_name] = {}
        results[model_name]['Train'] = train_metrics
        results[model_name]['Validation'] = val_metrics
        results[model_name]['Test'] = test_metrics
        results[model_name]['Train AUC'] = train_auc
        results[model_name]['Validation AUC'] = val_auc
        results[model_name]['Time'] = elapsed_time

        over_under_fitting.append({
            'Model': model_name,
            'Train F1': train_metrics['F1-score'],
            'Val F1': val_metrics['F1-score'],
            'Test F1': test_metrics['F1-score'],
            'Time': elapsed_time
        })

        best_models[model_name] = best_model

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.show()

    over_under_fitting_df = pd.DataFrame(over_under_fitting)
    over_under_fitting_df = over_under_fitting_df.sort_values(by='Val F1', ascending=False)

    return results, best_models, over_under_fitting_df

# Evaluate models
results, best_models, over_under_fitting_df = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
print("Model Evaluation Results (Test Set):")
for model_name, metrics in results.items():
    print(f"\n{model_name}:")
    for metric, value in metrics['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Display overfitting/underfitting summary
print("\nOverfitting/Underfitting Summary:")
print(over_under_fitting_df)

# Plotting Overfitting/Underfitting Analysis
plt.figure(figsize=(12, 6))
plt.plot(over_under_fitting_df['Model'], over_under_fitting_df['Train F1'], label='Train F1-score', marker='o')
plt.plot(over_under_fitting_df['Model'], over_under_fitting_df['Val F1'], label='Validation F1-score', marker='x')
plt.plot(over_under_fitting_df['Model'], over_under_fitting_df['Test F1'], label='Test F1-score', marker='s')
plt.xticks(rotation=90)
plt.xlabel('Model')
plt.ylabel('F1-score')
plt.title('Overfitting/Underfitting Analysis')
plt.legend()
plt.show()


# In[75]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from scikeras.wrappers import KerasClassifier
from scipy import stats

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier 1': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier()),
    'Hybrid Bagging': BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, random_state=42)
}

# Additional Stacking Classifier with more competitive base classifiers
meta_classifiers['Stacking Classifier 2'] = StackingClassifier(estimators=[
    ('rf', RandomForestClassifier(n_estimators=200)),
    ('lgbm', LGBMClassifier(n_estimators=200)),
    ('cat', CatBoostClassifier(iterations=200, verbose=0))
], final_estimator=XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric='logloss'))

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0)

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation, underfitting and overfitting checks
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []
    cv = StratifiedKFold(n_splits=5)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
        else:
            y_train_pred_proba = best_model.decision_function(X_train)
            y_val_pred_proba = best_model.decision_function(X_val)
            y_test_pred_proba = best_model.decision_function(X_test)

        train_auc = roc_auc_score(y_train, y_train_pred_proba)
        val_auc = roc_auc_score(y_val, y_val_pred_proba)
        fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred),
            'ROC AUC': roc_auc
        }

        if model_name not in results:
            results[model_name] = {}
        results[model_name]['Train'] = train_metrics
        results[model_name]['Validation'] = val_metrics
        results[model_name]['Test'] = test_metrics
        results[model_name]['Train AUC'] = train_auc
        results[model_name]['Validation AUC'] = val_auc
        results[model_name]['Time'] = elapsed_time

        over_under_fitting.append({
            'Model': model_name,
            'Train F1': train_metrics['F1-score'],
            'Val F1': val_metrics['F1-score'],
            'Test F1': test_metrics['F1-score'],
            'Time': elapsed_time
        })

        best_models[model_name] = best_model

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.show()

    over_under_fitting_df = pd.DataFrame(over_under_fitting)
    over_under_fitting_df = over_under_fitting_df.sort_values(by='Val F1', ascending=False)

    return results, best_models, over_under_fitting_df

# Evaluate models
results, best_models, over_under_fitting_df = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)

# Display results
print("Model Evaluation Results (Test Set):")
for model_name, metrics in results.items():
    print(f"\n{model_name}:")
    for metric, value in metrics['Test'].items():
        print(f"  {metric}: {value:.4f}")

# Display overfitting/underfitting summary
print("\nOverfitting/Underfitting Summary:")
print(over_under_fitting_df)

# Plotting Overfitting/Underfitting Analysis
plt.figure(figsize=(12, 6))
plt.plot(over_under_fitting_df['Model'], over_under_fitting_df['Train F1'], label='Train F1-score', marker='o')
plt.plot(over_under_fitting_df['Model'], over_under_fitting_df['Val F1'], label='Validation F1-score', marker='x')
plt.plot(over_under_fitting_df['Model'], over_under_fitting_df['Test F1'], label='Test F1-score', marker='s')
plt.xticks(rotation=90)
plt.xlabel('Model')
plt.ylabel('F1-score')
plt.title('Overfitting/Underfitting Analysis')
plt.legend()
plt.show()

# Plot all confusion matrices in a single row for comparison
fig, axes = plt.subplots(1, len(best_models), figsize=(20, 5))
for idx, (model_name, model) in enumerate(best_models.items()):
    y_test_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['0', '1'])
    disp.plot(ax=axes[idx], values_format='d')
    axes[idx].set_title(model_name)
plt.tight_layout()
plt.show()


# In[76]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

# Load the data
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k7.csv')

# Define features and target
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature transformation
pt = PowerTransformer(method='yeo-johnson')
X_train_transformed = pt.fit_transform(X_train)
X_test_transformed = pt.transform(X_test)

# Standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_transformed)
X_test_scaled = scaler.transform(X_test_transformed)

# First-level classifiers
level0 = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=5))
]

# Stacking ensemble
stacking = StackingClassifier(estimators=level0, final_estimator=LogisticRegression(random_state=42))

# Train the model
stacking.fit(X_train_scaled, y_train)

# Predictions
y_pred = stacking.predict(X_test_scaled)
y_pred_proba = stacking.predict_proba(X_test_scaled)[:, 1]

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f'Accuracy: {accuracy:.4f}')
print(f'ROC AUC: {roc_auc:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall: {recall:.4f}')
print(f'F1 Score: {f1:.4f}')
print(f'Confusion Matrix:\n{conf_matrix}')

# Plot ROC curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.figure()
plt.plot(fpr, tpr, color='blue', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()


# In[78]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.ensemble import StackingClassifier

# Load the data
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k7.csv')

# Define features and target
X = data.drop(columns=['cardio'])
y = data['cardio']

# Print number of samples and target distribution
print(f'Number of samples: {len(data)}')
print(f'Target distribution:\n{y.value_counts(normalize=True)}')

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature transformation
pt = PowerTransformer(method='yeo-johnson')
X_train_transformed = pt.fit_transform(X_train)
X_test_transformed = pt.transform(X_test)

# Standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_transformed)
X_test_scaled = scaler.transform(X_test_transformed)

# First-level classifiers
level0 = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=5)),
    ('ada', AdaBoostClassifier(n_estimators=100, random_state=42))
]

# Hybrid model: GradientBoosting + LogisticRegression
class HybridModel(BaseEstimator, ClassifierMixin):
    def __init__(self):
        self.gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.lr = LogisticRegression(random_state=42)
        
    def fit(self, X, y):
        self.gb.fit(X, y)
        X_gb = self.gb.apply(X)[:, :, 0]
        self.lr.fit(X_gb, y)
        
    def predict(self, X):
        X_gb = self.gb.apply(X)[:, :, 0]
        return self.lr.predict(X_gb)
    
    def predict_proba(self, X):
        X_gb = self.gb.apply(X)[:, :, 0]
        return self.lr.predict_proba(X_gb)

hybrid = HybridModel()

# Ensemble model: VotingClassifier
voting = VotingClassifier(estimators=level0, voting='soft')

# Stacking ensemble
stacking = StackingClassifier(estimators=level0, final_estimator=LogisticRegression(random_state=42))

# Initialize variables for ROC curves and timing costs
plt.figure(figsize=(10, 8))
colors = ['blue', 'green', 'red', 'cyan', 'magenta', 'orange', 'black']
model_names = ['RandomForest', 'GradientBoosting', 'KNeighbors', 'AdaBoost', 'Hybrid', 'Voting', 'Stacking']
fpr_dict, tpr_dict, roc_auc_dict = {}, {}, {}
timing_costs = {}

# Function to evaluate, plot ROC curves, and measure timing costs for each model
def evaluate_and_plot(model, model_name, color):
    start_time = time.time()
    model.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time

    start_time = time.time()
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    prediction_time = time.time() - start_time

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)

    # Print metrics
    print(f'{model_name} Model:')
    print(f'Accuracy: {accuracy:.4f}')
    print(f'ROC AUC: {roc_auc:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1:.4f}')
    print(f'Confusion Matrix:\n{conf_matrix}\n')
    print(f'Training Time: {training_time:.4f} seconds')
    print(f'Prediction Time: {prediction_time:.4f} seconds\n')

    # Store timing costs
    timing_costs[model_name] = {'training_time': training_time, 'prediction_time': prediction_time}

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, lw=2, label=f'{model_name} (area = {roc_auc:.2f})')
    fpr_dict[model_name] = fpr
    tpr_dict[model_name] = tpr
    roc_auc_dict[model_name] = roc_auc

# Evaluate and plot ROC curves for each model
for idx, (name, model) in enumerate(level0 + [('hybrid', hybrid), ('voting', voting), ('stacking', stacking)]):
    evaluate_and_plot(model, model_names[idx], colors[idx])

# Plotting the ROC curve
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curves')
plt.legend(loc="lower right")
plt.show()

# Print timing costs
print("Timing Costs:")
for model_name, times in timing_costs.items():
    print(f'{model_name} - Training Time: {times["training_time"]:.4f} seconds, Prediction Time: {times["prediction_time"]:.4f} seconds')


# In[79]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.ensemble import StackingClassifier
from scipy.stats import zscore

# Load the data
data = pd.read_csv('C:\\Users\\kahra\\Desktop\\253k70k7.csv')

# Define features and target
X = data.drop(columns=['cardio'])
y = data['cardio']

# Print initial number of samples and target distribution
print(f'Initial number of samples: {len(data)}')
print(f'Initial target distribution:\n{y.value_counts(normalize=True)}')

# Remove duplicate rows
data = data.drop_duplicates()
X = data.drop(columns=['cardio'])
y = data['cardio']

# Print number of samples after removing duplicates
print(f'Number of samples after removing duplicates: {len(data)}')

# Handle missing values (if any)
X = X.fillna(X.mean())

# Feature transformation and standardization
pt = PowerTransformer(method='yeo-johnson')
X_transformed = pt.fit_transform(X)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_transformed)

# Remove outliers using z-score
z_scores = np.abs(zscore(X_scaled))
X_filtered = X_scaled[(z_scores < 3).all(axis=1)]
y_filtered = y[(z_scores < 3).all(axis=1)]

# Print number of samples and target distribution after preprocessing
print(f'Number of samples after preprocessing: {len(X_filtered)}')
print(f'Target distribution after preprocessing:\n{y_filtered.value_counts(normalize=True)}')

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_filtered, y_filtered, test_size=0.2, random_state=42)

# First-level classifiers
level0 = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=5)),
    ('ada', AdaBoostClassifier(n_estimators=100, random_state=42))
]

# Hybrid model: GradientBoosting + LogisticRegression
class HybridModel(BaseEstimator, ClassifierMixin):
    def __init__(self):
        self.gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.lr = LogisticRegression(random_state=42)
        
    def fit(self, X, y):
        self.gb.fit(X, y)
        X_gb = self.gb.apply(X)[:, :, 0]
        self.lr.fit(X_gb, y)
        
    def predict(self, X):
        X_gb = self.gb.apply(X)[:, :, 0]
        return self.lr.predict(X_gb)
    
    def predict_proba(self, X):
        X_gb = self.gb.apply(X)[:, :, 0]
        return self.lr.predict_proba(X_gb)

hybrid = HybridModel()

# Ensemble model: VotingClassifier
voting = VotingClassifier(estimators=level0, voting='soft')

# Stacking ensemble
stacking = StackingClassifier(estimators=level0, final_estimator=LogisticRegression(random_state=42))

# Initialize variables for ROC curves and timing costs
plt.figure(figsize=(10, 8))
colors = ['blue', 'green', 'red', 'cyan', 'magenta', 'orange', 'black']
model_names = ['RandomForest', 'GradientBoosting', 'KNeighbors', 'AdaBoost', 'Hybrid', 'Voting', 'Stacking']
fpr_dict, tpr_dict, roc_auc_dict = {}, {}, {}
timing_costs = {}
confusion_matrices = {}

# Function to evaluate, plot ROC curves, and measure timing costs for each model
def evaluate_and_plot(model, model_name, color):
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    start_time = time.time()
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    prediction_time = time.time() - start_time

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)

    # Print metrics
    print(f'{model_name} Model:')
    print(f'Accuracy: {accuracy:.4f}')
    print(f'ROC AUC: {roc_auc:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1:.4f}')
    print(f'Confusion Matrix:\n{conf_matrix}\n')
    print(f'Training Time: {training_time:.4f} seconds')
    print(f'Prediction Time: {prediction_time:.4f} seconds\n')

    # Store timing costs and confusion matrices
    timing_costs[model_name] = {'training_time': training_time, 'prediction_time': prediction_time}
    confusion_matrices[model_name] = conf_matrix

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, lw=2, label=f'{model_name} (area = {roc_auc:.2f})')
    fpr_dict[model_name] = fpr
    tpr_dict[model_name] = tpr
    roc_auc_dict[model_name] = roc_auc

# Evaluate and plot ROC curves for each model
for idx, (name, model) in enumerate(level0 + [('hybrid', hybrid), ('voting', voting), ('stacking', stacking)]):
    evaluate_and_plot(model, model_names[idx], colors[idx])

# Plotting the ROC curve
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curves')
plt.legend(loc="lower right")
plt.show()

# Visualization of confusion matrices
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.ravel()
for idx, model_name in enumerate(model_names):
    sns.heatmap(confusion_matrices[model_name], annot=True, fmt='d', ax=axes[idx], cmap='Blues')
    axes[idx].set_title(f'{model_name} Confusion Matrix')
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('True')
plt.tight_layout()
plt.show()

# Print timing costs
print("Timing Costs:")
for model_name, times in timing_costs.items():
    print(f'{model_name} - Training Time: {times["training_time"]:.4f} seconds, Prediction Time: {times["prediction_time"]:.4f} seconds')

# Plot timing costs
training_times = [times['training_time'] for times in timing_costs.values()]
prediction_times = [times['prediction_time'] for times in timing_costs.values()]

x = np.arange(len(model_names))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
bar1 = ax.bar(x - width/2, training_times, width, label='Training Time')
bar2 = ax.bar(x + width/2, prediction_times, width, label='Prediction Time')

ax.set_xlabel('Models')
ax.set_ylabel('Time (seconds)')
ax.set_title('Training and Prediction Times for Different Models')
ax.set_xticks(x)
ax.set_xticklabels(model_names)
ax.legend()

for bar in bar1 + bar2:
    height = bar.get_height()
    ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

plt.show()


# In[99]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import SelectKBest, f_classif
import optuna

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Balancing the dataset
smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Feature Selection
selector = SelectKBest(score_func=f_classif, k='all')
X_train = selector.fit_transform(X_train, y_train)
X_val = selector.transform(X_val)
X_test = selector.transform(X_test)

# Convert numpy arrays back to DataFrames for column transformer
X_train = pd.DataFrame(X_train, columns=X.columns)
X_val = pd.DataFrame(X_val, columns=X.columns)
X_test = pd.DataFrame(X_test, columns=X.columns)

# Preprocessing: scaling and imputation
numeric_features = X.columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier()),
    'Hybrid Bagging': BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, random_state=42)  # Updated parameter name
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0)

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation, underfitting and overfitting checks
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []
    cv = StratifiedKFold(n_splits=5)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_pred_train = best_model.predict(X_train)
        y_pred_val = best_model.predict(X_val)
        y_pred_test = best_model.predict(X_test)

        train_acc = accuracy_score(y_train, y_pred_train)
        val_acc = accuracy_score(y_val, y_pred_val)
        test_acc = accuracy_score(y_test, y_pred_test)

        results[model_name] = {
            'Train Accuracy': train_acc,
            'Validation Accuracy': val_acc,
            'Test Accuracy': test_acc,
            'Precision': precision_score(y_test, y_pred_test),
            'Recall': recall_score(y_test, y_pred_test),
            'F1 Score': f1_score(y_test, y_pred_test),
            'ROC AUC': roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1])
        }

        fpr, tpr, _ = roc_curve(y_test, best_model.predict_proba(X_test)[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (area = {roc_auc:.2f})')

        best_models[model_name] = best_model

        # Underfitting and Overfitting detection
        if train_acc > val_acc and train_acc - val_acc > 0.1:
            over_under_fitting.append((model_name, 'Overfitting'))
        elif train_acc < val_acc and val_acc - train_acc > 0.1:
            over_under_fitting.append((model_name, 'Underfitting'))

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.show()

    # Print results
    print("\nModel Performance:")
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        for metric_name, metric_value in metrics.items():
            print(f"  {metric_name}: {metric_value:.4f}")

    print("\nTraining Times (in seconds):")
    for model_name, elapsed_time in times.items():
        print(f"  {model_name}: {elapsed_time:.2f} seconds")

    print("\nUnderfitting/Overfitting Detection:")
    for model_name, status in over_under_fitting:
        print(f"  {model_name}: {status}")

    return results, best_models, times

# Run evaluation
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)


# In[100]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import SelectKBest, f_classif
import optuna

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
from scipy import stats
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Balancing the dataset
smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Feature Selection
selector = SelectKBest(score_func=f_classif, k='all')
X_train = selector.fit_transform(X_train, y_train)
X_val = selector.transform(X_val)
X_test = selector.transform(X_test)

# Convert numpy arrays back to DataFrames for column transformer
X_train = pd.DataFrame(X_train, columns=X.columns)
X_val = pd.DataFrame(X_val, columns=X.columns)
X_test = pd.DataFrame(X_test, columns=X.columns)

# Preprocessing: scaling and imputation
numeric_features = X.columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier()),
    'Hybrid Bagging': BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, random_state=42)  # Updated parameter name
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0)

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Decision Tree': {'max_depth': [None, 5, 10, 20]},
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation, underfitting and overfitting checks
def evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []
    cv = StratifiedKFold(n_splits=5)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_pred_train = best_model.predict(X_train)
        y_pred_val = best_model.predict(X_val)
        y_pred_test = best_model.predict(X_test)

        train_acc = accuracy_score(y_train, y_pred_train)
        val_acc = accuracy_score(y_val, y_pred_val)
        test_acc = accuracy_score(y_test, y_pred_test)

        results[model_name] = {
            'Train Accuracy': train_acc,
            'Validation Accuracy': val_acc,
            'Test Accuracy': test_acc,
            'Precision': precision_score(y_test, y_pred_test),
            'Recall': recall_score(y_test, y_pred_test),
            'F1 Score': f1_score(y_test, y_pred_test),
            'ROC AUC': roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1])
        }

        fpr, tpr, _ = roc_curve(y_test, best_model.predict_proba(X_test)[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (area = {roc_auc:.2f})')

        best_models[model_name] = best_model

        # Underfitting and Overfitting detection
        if train_acc > val_acc and train_acc - val_acc > 0.1:
            over_under_fitting.append((model_name, 'Overfitting'))
        elif train_acc < val_acc and val_acc - train_acc > 0.1:
            over_under_fitting.append((model_name, 'Underfitting'))

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred_test)
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.show()

    # Print results
    print("\nModel Performance:")
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        for metric_name, metric_value in metrics.items():
            print(f"  {metric_name}: {metric_value:.4f}")

    print("\nTraining Times (in seconds):")
    for model_name, elapsed_time in times.items():
        print(f"  {model_name}: {elapsed_time:.2f} seconds")

    print("\nUnderfitting/Overfitting Detection:")
    for model_name, status in over_under_fitting:
        print(f"  {model_name}: {status}")

    # Plot bar charts for accuracy metrics and training times
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    metrics = ['Train Accuracy', 'Validation Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']

    # Accuracy Metrics
    for metric in metrics:
        metric_values = [results[model][metric] for model in results]
        axs[0].barh(list(results.keys()), metric_values, label=metric)
    axs[0].set_title('Accuracy Metrics')
    axs[0].set_xlabel('Score')
    axs[0].legend(loc='best')

    # Training Times
    training_times = [times[model] for model in times]
    axs[1].barh(list(times.keys()), training_times, color='skyblue')
    axs[1].set_title('Training Times')
    axs[1].set_xlabel('Time (seconds)')

    plt.tight_layout()
    plt.show()

    return results, best_models, times

# Run evaluation
results, best_models, times = evaluate_models(X_train, X_val, X_test, y_train, y_val, y_test)


# In[104]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with z-score
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
data = data[(z_scores < 3).all(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation with SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Evaluation with Random Under Sampling
rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)

results_rus, best_models_rus, times_rus, over_under_fitting_rus = evaluate_models_cv(X_train_rus, X_val, X_test, y_train_rus, y_val, y_test)

# Print summary results
print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

print("\nSummary Results (Random Under Sampling):")
for model_name, metrics in results_rus.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_smote, 'SMOTE')
plot_over_under_fitting(over_under_fitting_rus, 'Random Under Sampling')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_smote, X_test, y_test, 'SMOTE')
plot_confusion_matrices(best_models_rus, X_test, y_test, 'Random Under Sampling')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times_smote, 'SMOTE')
plot_training_times(times_rus, 'Random Under Sampling')


# In[105]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with IQR
Q1 = data.quantile(0.25)
Q3 = data.quantile(0.75)
IQR = Q3 - Q1
data = data[~((data < (Q1 - 1.5 * IQR)) |(data > (Q3 + 1.5 * IQR))).any(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation with SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Evaluation with Random Under Sampling
rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)

results_rus, best_models_rus, times_rus, over_under_fitting_rus = evaluate_models_cv(X_train_rus, X_val, X_test, y_train_rus, y_val, y_test)

# Print summary results
print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

print("\nSummary Results (Random Under Sampling):")
for model_name, metrics in results_rus.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_smote, 'SMOTE')
plot_over_under_fitting(over_under_fitting_rus, 'Random Under Sampling')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_smote, X_test, y_test, 'SMOTE')
plot_confusion_matrices(best_models_rus, X_test, y_test, 'Random Under Sampling')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times_smote, 'SMOTE')
plot_training_times(times_rus, 'Random Under Sampling')


# In[106]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with IQR (less aggressive)
Q1 = data.quantile(0.25)
Q3 = data.quantile(0.75)
IQR = Q3 - Q1
data = data[~((data < (Q1 - 3 * IQR)) |(data > (Q3 + 3 * IQR))).any(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Feature Engineering (if applicable)
# Example: Creating new features, polynomial features, etc.
# X_train['bmi'] = X_train['weight'] / (X_train['height'] / 100) ** 2
# X_val['bmi'] = X_val['weight'] / (X_val['height'] / 100) ** 2
# X_test['bmi'] = X_test['weight'] / (X_test['height'] / 100) ** 2

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation with SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Evaluation with Random Under Sampling
rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)

results_rus, best_models_rus, times_rus, over_under_fitting_rus = evaluate_models_cv(X_train_rus, X_val, X_test, y_train_rus, y_val, y_test)

# Print summary results
print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

print("\nSummary Results (Random Under Sampling):")
for model_name, metrics in results_rus.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_smote, 'SMOTE')
plot_over_under_fitting(over_under_fitting_rus, 'Random Under Sampling')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_smote, X_test, y_test, 'SMOTE')
plot_confusion_matrices(best_models_rus, X_test, y_test, 'Random Under Sampling')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times_smote, 'SMOTE')
plot_training_times(times_rus, 'Random Under Sampling')


# In[107]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handling outliers with IQR (less aggressive)
Q1 = data.quantile(0.25)
Q3 = data.quantile(0.75)
IQR = Q3 - Q1
data = data[~((data < (Q1 - 6 * IQR)) |(data > (Q3 + 6 * IQR))).any(axis=1)]
print(f"After removing outliers: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Feature Engineering (if applicable)
# Example: Creating new features, polynomial features, etc.
# X_train['bmi'] = X_train['weight'] / (X_train['height'] / 100) ** 2
# X_val['bmi'] = X_val['weight'] / (X_val['height'] / 100) ** 2
# X_test['bmi'] = X_test['weight'] / (X_test['height'] / 100) ** 2

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation with SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Evaluation with Random Under Sampling
rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)

results_rus, best_models_rus, times_rus, over_under_fitting_rus = evaluate_models_cv(X_train_rus, X_val, X_test, y_train_rus, y_val, y_test)

# Print summary results
print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

print("\nSummary Results (Random Under Sampling):")
for model_name, metrics in results_rus.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_smote, 'SMOTE')
plot_over_under_fitting(over_under_fitting_rus, 'Random Under Sampling')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_smote, X_test, y_test, 'SMOTE')
plot_confusion_matrices(best_models_rus, X_test, y_test, 'Random Under Sampling')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times_smote, 'SMOTE')
plot_training_times(times_rus, 'Random Under Sampling')


# In[108]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Remove duplicates
data = data.drop_duplicates()
print(f"After removing duplicates: {data.shape}")

## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Feature Engineering (if applicable)
# Example: Creating new features, polynomial features, etc.
# X_train['bmi'] = X_train['weight'] / (X_train['height'] / 100) ** 2
# X_val['bmi'] = X_val['weight'] / (X_val['height'] / 100) ** 2
# X_test['bmi'] = X_test['weight'] / (X_test['height'] / 100) ** 2

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation
results, best_models, times, over_under_fitting = evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test)

# Print summary results
print("\nSummary Results:")
for model_name, metrics in results.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting, 'Performance Comparison')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models, X_test, y_test, 'Test Set')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times, 'Model Training Times')


# In[109]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation
results, best_models, times, over_under_fitting = evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test)

# Print summary results
print("\nSummary Results:")
for model_name, metrics in results.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting, 'Performance Comparison')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models, X_test, y_test, 'Test Set')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times, 'Model Training Times')


# In[110]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train_smote.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation with SMOTE
results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Print summary results
print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_smote, 'Performance Comparison (SMOTE)')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_smote, X_test, y_test, 'Test Set (SMOTE)')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times_smote, 'Model Training Times (SMOTE)')


# In[111]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Count of positive and negative samples before SMOTE
print("Sample size before SMOTE:")
print(data['cardio'].value_counts())

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Count of positive and negative samples after SMOTE
print("Sample size after SMOTE:")
print(pd.Series(y_train_smote).value_counts())

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train_smote.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation with SMOTE
results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Print summary results
print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_smote, 'Performance Comparison (SMOTE)')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_smote, X_test, y_test, 'Test Set (SMOTE)')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for All Metrics
def plot_all_metrics(results, title):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC AUC']
    all_metrics = {metric: [] for metric in metrics}

    for model_name, result in results.items():
        for metric in metrics:
            if metric in result['Validation']:
                all_metrics[metric].append((model_name, result['Validation'][metric]))

    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        metric_data = sorted(all_metrics[metric], key=lambda x: x[1], reverse=True)
        model_names, values = zip(*metric_data)

        axes[i].barh(model_names, values)
        axes[i].set_title(f'{metric} - {title}')
        axes[i].set_xlabel(metric)
        axes[i].invert_yaxis()

    plt.tight_layout()
    plt.show()

plot_all_metrics(results_smote, 'Validation Metrics (SMOTE)')


# In[112]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Count of positive and negative samples before SMOTE
print("Sample size before SMOTE:")
print(data['cardio'].value_counts())

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Count of positive and negative samples after SMOTE
print("Sample size after SMOTE:")
print(pd.Series(y_train_smote).value_counts())

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train_smote.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation with SMOTE
results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Print summary results
print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1'])
    over_under_df['Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Difference'])
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train and Validation F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_smote, 'Performance Comparison (SMOTE)')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_smote, X_test, y_test, 'Test Set (SMOTE)')

# Pie Chart for Model Training Times
def plot_training_times(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for All Metrics
def plot_all_metrics(results, title):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC AUC']
    all_metrics = {metric: [] for metric in metrics}

    for model_name, result in results.items():
        for metric in metrics:
            if metric in result['Validation']:
                all_metrics[metric].append((model_name, result['Validation'][metric]))

    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        metric_data = sorted(all_metrics[metric], key=lambda x: x[1], reverse=True)
        model_names, values = zip(*metric_data)

        axes[i].barh(model_names, values)
        axes[i].set_title(f'{metric} - {title}')
        axes[i].set_xlabel(metric)
        axes[i].invert_yaxis()

    plt.tight_layout()
    plt.show()

plot_all_metrics(results_smote, 'Validation Metrics (SMOTE)')


# In[113]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Count of positive and negative samples before SMOTE
print("Sample size before SMOTE:")
print(data['cardio'].value_counts())

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Count of positive and negative samples after SMOTE
print("Sample size after SMOTE:")
print(pd.Series(y_train_smote).value_counts())

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train_smote.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            best_model = grid_search.fit(X_train, y_train).best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_metrics['ROC AUC'] = roc_auc_score(y_test, y_test_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics, 'Test': test_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")
        print(f"Test Metrics: {test_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score'], test_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation without SMOTE
results_no_smote, best_models_no_smote, times_no_smote, over_under_fitting_no_smote = evaluate_models_cv(X_train, X_val, X_test, y_train, y_val, y_test)

# Evaluation with SMOTE
results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, X_val, X_test, y_train_smote, y_val, y_test)

# Print summary results
print("\nSummary Results (No SMOTE):")
for model_name, metrics in results_no_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1', 'Test_F1'])
    over_under_df['Train-Val Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']
    over_under_df['Train-Test Difference'] = over_under_df['Train_F1'] - over_under_df['Test_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Test_F1'], label='Test F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation vs Test F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Train-Val Difference'], label='Train-Val Difference')
    plt.bar(over_under_df['Model'], over_under_df['Train-Test Difference'], bottom=over_under_df['Train-Val Difference'], label='Train-Test Difference')
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train, Validation, and Test F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_no_smote, 'Performance Comparison (No SMOTE)')
plot_over_under_fitting(over_under_fitting_smote, 'Performance Comparison (SMOTE)')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_no_smote, X_test, y_test, 'Test Set (No SMOTE)')
plot_confusion_matrices(best_models_smote, X_test, y_test, 'Test Set (SMOTE)')

# Pie Chart for Model Training Times
def plot_training_times_pie(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times_pie(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_pie(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for Model Training Times
def plot_training_times_bar(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(12, 6))
    plt.bar(times_df['Model'], times_df['Time'], color='skyblue')
    plt.xticks(rotation=90)
    plt.title(f'Training Time for Each Model - {title}')
    plt.xlabel('Model')
    plt.ylabel('Training Time (seconds)')
    plt.grid(True)
    plt.show()

plot_training_times_bar(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_bar(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for All Metrics
def plot_all_metrics(results, title):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC AUC']
    phases = ['Train', 'Validation', 'Test']
    all_metrics = {metric: {phase: [] for phase in phases} for metric in metrics}

    for model_name, result in results.items():
        for phase in phases:
            for metric in metrics:
                if metric in result[phase]:
                    all_metrics[metric][phase].append((model_name, result[phase][metric]))

    fig, axes = plt.subplots(len(metrics), len(phases), figsize=(20, 25))
    fig.suptitle(title, fontsize=16)

    for i, metric in enumerate(metrics):
        for j, phase in enumerate(phases):
            metric_data = sorted(all_metrics[metric][phase], key=lambda x: x[1], reverse=True)
            model_names, values = zip(*metric_data)

            axes[i, j].barh(model_names, values, color='skyblue')
            axes[i, j].set_title(f'{phase} {metric}')
            axes[i, j].set_xlabel(metric)
            axes[i, j].invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

plot_all_metrics(results_no_smote, 'Performance Metrics (No SMOTE)')
plot_all_metrics(results_smote, 'Performance Metrics (SMOTE)')


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Count of positive and negative samples before SMOTE
print("Sample size before SMOTE:")
print(data['cardio'].value_counts())

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Count of positive and negative samples after SMOTE
print("Sample size after SMOTE:")
print(pd.Series(y_train_smote).value_counts())

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train_smote.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, y_train, X_val, y_val, X_test, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = cross_val_predict(best_model, X_train, y_train, cv=cv)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = cross_val_predict(best_model, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_metrics['ROC AUC'] = roc_auc_score(y_test, y_test_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics, 'Test': test_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")
        print(f"Test Metrics: {test_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score'], test_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation without SMOTE
results_no_smote, best_models_no_smote, times_no_smote, over_under_fitting_no_smote = evaluate_models_cv(X_train, y_train, X_val, y_val, X_test, y_test)

# Evaluation with SMOTE
results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, y_train_smote, X_val, y_val, X_test, y_test)

# Print summary results
print("\nSummary Results (No SMOTE):")
for model_name, metrics in results_no_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1', 'Test_F1'])
    over_under_df['Train-Val Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']
    over_under_df['Train-Test Difference'] = over_under_df['Train_F1'] - over_under_df['Test_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Test_F1'], label='Test F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation vs Test F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Train-Val Difference'], label='Train-Val Difference')
    plt.bar(over_under_df['Model'], over_under_df['Train-Test Difference'], bottom=over_under_df['Train-Val Difference'], label='Train-Test Difference')
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train, Validation, and Test F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_no_smote, 'Performance Comparison (No SMOTE)')
plot_over_under_fitting(over_under_fitting_smote, 'Performance Comparison (SMOTE)')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_no_smote, X_test, y_test, 'Test Set (No SMOTE)')
plot_confusion_matrices(best_models_smote, X_test, y_test, 'Test Set (SMOTE)')

# Pie Chart for Model Training Times
def plot_training_times_pie(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times_pie(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_pie(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for Model Training Times
def plot_training_times_bar(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(12, 6))
    plt.bar(times_df['Model'], times_df['Time'], color='skyblue')
    plt.xticks(rotation=90)
    plt.title(f'Training Time for Each Model - {title}')
    plt.xlabel('Model')
    plt.ylabel('Training Time (seconds)')
    plt.grid(True)
    plt.show()

plot_training_times_bar(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_bar(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for All Metrics
def plot_all_metrics(results, title):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC AUC']
    phases = ['Train', 'Validation', 'Test']
    all_metrics = {metric: {phase: [] for phase in phases} for metric in metrics}

    for model_name, result in results.items():
        for phase in phases:
            for metric in metrics:
                if metric in result[phase]:
                    all_metrics[metric][phase].append((model_name, result[phase][metric]))

    fig, axes = plt.subplots(len(metrics), len(phases), figsize=(20, 25))
    fig.suptitle(title, fontsize=16)

    for i, metric in enumerate(metrics):
        for j, phase in enumerate(phases):
            metric_data = sorted(all_metrics[metric][phase], key=lambda x: x[1], reverse=True)
            model_names, values = zip(*metric_data)

            axes[i, j].barh(model_names, values, color='skyblue')
            axes[i, j].set_title(f'{phase} {metric}')
            axes[i, j].set_xlabel(metric)
            axes[i, j].invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

plot_all_metrics(results_no_smote, 'Performance Metrics (No SMOTE)')
plot_all_metrics(results_smote, 'Performance Metrics (SMOTE)')


# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Count of positive and negative samples before SMOTE
print("Sample size before SMOTE:")
print(data['cardio'].value_counts())

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Count of positive and negative samples after SMOTE
print("Sample size after SMOTE:")
print(pd.Series(y_train_smote).value_counts())

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'KNN': KNeighborsClassifier(),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'Bagging Classifier': BaggingClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train_smote.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'AdaBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'KNN': {'n_neighbors': [5, 10, 20]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, y_train, X_val, y_val, X_test, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = cross_val_predict(best_model, X_train, y_train, cv=cv)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = cross_val_predict(best_model, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_metrics['ROC AUC'] = roc_auc_score(y_test, y_test_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics, 'Test': test_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")
        print(f"Test Metrics: {test_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score'], test_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation without SMOTE
results_no_smote, best_models_no_smote, times_no_smote, over_under_fitting_no_smote = evaluate_models_cv(X_train, y_train, X_val, y_val, X_test, y_test)

# Evaluation with SMOTE
results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, y_train_smote, X_val, y_val, X_test, y_test)

# Print summary results
print("\nSummary Results (No SMOTE):")
for model_name, metrics in results_no_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1', 'Test_F1'])
    over_under_df['Train-Val Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']
    over_under_df['Train-Test Difference'] = over_under_df['Train_F1'] - over_under_df['Test_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Test_F1'], label='Test F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation vs Test F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Train-Val Difference'], label='Train-Val Difference')
    plt.bar(over_under_df['Model'], over_under_df['Train-Test Difference'], bottom=over_under_df['Train-Val Difference'], label='Train-Test Difference')
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train, Validation, and Test F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_no_smote, 'Performance Comparison (No SMOTE)')
plot_over_under_fitting(over_under_fitting_smote, 'Performance Comparison (SMOTE)')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_no_smote, X_test, y_test, 'Test Set (No SMOTE)')
plot_confusion_matrices(best_models_smote, X_test, y_test, 'Test Set (SMOTE)')

# Pie Chart for Model Training Times
def plot_training_times_pie(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times_pie(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_pie(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for Model Training Times
def plot_training_times_bar(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(12, 6))
    plt.bar(times_df['Model'], times_df['Time'], color='skyblue')
    plt.xticks(rotation=90)
    plt.title(f'Training Time for Each Model - {title}')
    plt.xlabel('Model')
    plt.ylabel('Training Time (seconds)')
    plt.grid(True)
    plt.show()

plot_training_times_bar(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_bar(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for All Metrics
def plot_all_metrics(results, title):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC AUC']
    phases = ['Train', 'Validation', 'Test']
    all_metrics = {metric: {phase: [] for phase in phases} for metric in metrics}

    for model_name, result in results.items():
        for phase in phases:
            for metric in metrics:
                if metric in result[phase]:
                    all_metrics[metric][phase].append((model_name, result[phase][metric]))

    fig, axes = plt.subplots(len(metrics), len(phases), figsize=(20, 25))
    fig.suptitle(title, fontsize=16)

    for i, metric in enumerate(metrics):
        for j, phase in enumerate(phases):
            metric_data = sorted(all_metrics[metric][phase], key=lambda x: x[1], reverse=True)
            model_names, values = zip(*metric_data)

            axes[i, j].barh(model_names, values, color='skyblue')
            axes[i, j].set_title(f'{phase} {metric}')
            axes[i, j].set_xlabel(metric)
            axes[i, j].invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

plot_all_metrics(results_no_smote, 'Performance Metrics (No SMOTE)')
plot_all_metrics(results_smote, 'Performance Metrics (SMOTE)')


# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Count of positive and negative samples before SMOTE
print("Sample size before SMOTE:")
print(data['cardio'].value_counts())

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Count of positive and negative samples after SMOTE
print("Sample size after SMOTE:")
print(pd.Series(y_train_smote).value_counts())

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# ANN Model
def create_ann():
    model = Sequential()
    model.add(Dense(64, input_dim=X_train_smote.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['ANN'] = KerasClassifier(model=create_ann, epochs=100, batch_size=32, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, y_train, X_val, y_val, X_test, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = cross_val_predict(best_model, X_train, y_train, cv=cv)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = cross_val_predict(best_model, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_metrics['ROC AUC'] = roc_auc_score(y_test, y_test_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics, 'Test': test_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")
        print(f"Test Metrics: {test_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score'], test_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation without SMOTE
results_no_smote, best_models_no_smote, times_no_smote, over_under_fitting_no_smote = evaluate_models_cv(X_train, y_train, X_val, y_val, X_test, y_test)

# Evaluation with SMOTE
results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, y_train_smote, X_val, y_val, X_test, y_test)

# Print summary results
print("\nSummary Results (No SMOTE):")
for model_name, metrics in results_no_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1', 'Test_F1'])
    over_under_df['Train-Val Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']
    over_under_df['Train-Test Difference'] = over_under_df['Train_F1'] - over_under_df['Test_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Test_F1'], label='Test F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation vs Test F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Train-Val Difference'], label='Train-Val Difference')
    plt.bar(over_under_df['Model'], over_under_df['Train-Test Difference'], bottom=over_under_df['Train-Val Difference'], label='Train-Test Difference')
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train, Validation, and Test F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_no_smote, 'Performance Comparison (No SMOTE)')
plot_over_under_fitting(over_under_fitting_smote, 'Performance Comparison (SMOTE)')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_no_smote, X_test, y_test, 'Test Set (No SMOTE)')
plot_confusion_matrices(best_models_smote, X_test, y_test, 'Test Set (SMOTE)')

# Pie Chart for Model Training Times
def plot_training_times_pie(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times_pie(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_pie(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for Model Training Times
def plot_training_times_bar(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(12, 6))
    plt.bar(times_df['Model'], times_df['Time'], color='skyblue')
    plt.xticks(rotation=90)
    plt.title(f'Training Time for Each Model - {title}')
    plt.xlabel('Model')
    plt.ylabel('Training Time (seconds)')
    plt.grid(True)
    plt.show()

plot_training_times_bar(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_bar(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for All Metrics
def plot_all_metrics(results, title):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC AUC']
    phases = ['Train', 'Validation', 'Test']
    all_metrics = {metric: {phase: [] for phase in phases} for metric in metrics}

    for model_name, result in results.items():
        for phase in phases:
            for metric in metrics:
                if metric in result[phase]:
                    all_metrics[metric][phase].append((model_name, result[phase][metric]))

    fig, axes = plt.subplots(len(metrics), len(phases), figsize=(20, 25))
    fig.suptitle(title, fontsize=16)

    for i, metric in enumerate(metrics):
        for j, phase in enumerate(phases):
            metric_data = sorted(all_metrics[metric][phase], key=lambda x: x[1], reverse=True)
            model_names, values = zip(*metric_data)

            axes[i, j].barh(model_names, values, color='skyblue')
            axes[i, j].set_title(f'{phase} {metric}')
            axes[i, j].set_xlabel(metric)
            axes[i, j].invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

plot_all_metrics(results_no_smote, 'Performance Metrics (No SMOTE)')
plot_all_metrics(results_smote, 'Performance Metrics (SMOTE)')


# In[4]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Count of positive and negative samples
print("Sample size before any processing:")
print(data['cardio'].value_counts())

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test) with stratification
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Display class distribution in train, validation, and test sets
print("Class distribution in training set:")
print(y_train.value_counts())
print("Class distribution in validation set:")
print(y_val.value_counts())
print("Class distribution in test set:")
print(y_test.value_counts())

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply SMOTE to handle class imbalance only on the training set
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Ensure validation and test sets remain balanced
X_val, y_val = smote.fit_resample(X_val, y_val)
X_test, y_test = smote.fit_resample(X_test, y_test)

# Display class distribution after SMOTE
print("Class distribution in training set after SMOTE:")
print(pd.Series(y_train_smote).value_counts())
print("Class distribution in validation set after SMOTE:")
print(pd.Series(y_val).value_counts())
print("Class distribution in test set after SMOTE:")
print(pd.Series(y_test).value_counts())

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# Faster NN Model
def create_faster_nn():
    model = Sequential()
    model.add(Dense(32, input_dim=X_train_smote.shape[1], activation='relu'))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['Faster NN'] = KerasClassifier(model=create_faster_nn, epochs=50, batch_size=64, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, y_train, X_val, y_val, X_test, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = cross_val_predict(best_model, X_train, y_train, cv=cv)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred),
            'Recall': recall_score(y_train, y_train_pred),
            'F1-score': f1_score(y_train, y_train_pred)
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred),
            'Recall': recall_score(y_val, y_val_pred),
            'F1-score': f1_score(y_val, y_val_pred)
        }

        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred),
            'Recall': recall_score(y_test, y_test_pred),
            'F1-score': f1_score(y_test, y_test_pred)
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = cross_val_predict(best_model, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_metrics['ROC AUC'] = roc_auc_score(y_test, y_test_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics, 'Test': test_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")
        print(f"Test Metrics: {test_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score'], test_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation without SMOTE
results_no_smote, best_models_no_smote, times_no_smote, over_under_fitting_no_smote = evaluate_models_cv(X_train, y_train, X_val, y_val, X_test, y_test)

# Evaluation with SMOTE
results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, y_train_smote, X_val, y_val, X_test, y_test)

# Print summary results
print("\nSummary Results (No SMOTE):")
for model_name, metrics in results_no_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1', 'Test_F1'])
    over_under_df['Train-Val Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']
    over_under_df['Train-Test Difference'] = over_under_df['Train_F1'] - over_under_df['Test_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Test_F1'], label='Test F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation vs Test F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Train-Val Difference'], label='Train-Val Difference')
    plt.bar(over_under_df['Model'], over_under_df['Train-Test Difference'], bottom=over_under_df['Train-Val Difference'], label='Train-Test Difference')
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train, Validation, and Test F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_no_smote, 'Performance Comparison (No SMOTE)')
plot_over_under_fitting(over_under_fitting_smote, 'Performance Comparison (SMOTE)')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_no_smote, X_test, y_test, 'Test Set (No SMOTE)')
plot_confusion_matrices(best_models_smote, X_test, y_test, 'Test Set (SMOTE)')

# Pie Chart for Model Training Times
def plot_training_times_pie(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times_pie(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_pie(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for Model Training Times
def plot_training_times_bar(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(12, 6))
    plt.bar(times_df['Model'], times_df['Time'], color='skyblue')
    plt.xticks(rotation=90)
    plt.title(f'Training Time for Each Model - {title}')
    plt.xlabel('Model')
    plt.ylabel('Training Time (seconds)')
    plt.grid(True)
    plt.show()

plot_training_times_bar(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_bar(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for All Metrics
def plot_all_metrics(results, title):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC AUC']
    phases = ['Train', 'Validation', 'Test']
    all_metrics = {metric: {phase: [] for phase in phases} for metric in metrics}

    for model_name, result in results.items():
        for phase in phases:
            for metric in metrics:
                if metric in result[phase]:
                    all_metrics[metric][phase].append((model_name, result[phase][metric]))

    fig, axes = plt.subplots(len(metrics), len(phases), figsize=(20, 25))
    fig.suptitle(title, fontsize=16)

    for i, metric in enumerate(metrics):
        for j, phase in enumerate(phases):
            metric_data = sorted(all_metrics[metric][phase], key=lambda x: x[1], reverse=True)
            model_names, values = zip(*metric_data)

            axes[i, j].barh(model_names, values, color='skyblue')
            axes[i, j].set_title(f'{phase} {metric}')
            axes[i, j].set_xlabel(metric)
            axes[i, j].invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

plot_all_metrics(results_no_smote, 'Performance Metrics (No SMOTE)')
plot_all_metrics(results_smote, 'Performance Metrics (SMOTE)')


# In[6]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, IsolationForest
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Count of positive and negative samples
print("Sample size before any processing:")
print(data['cardio'].value_counts())

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test) with stratification
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Display class distribution in train, validation, and test sets
print("Class distribution in training set:")
print(y_train.value_counts())
print("Class distribution in validation set:")
print(y_val.value_counts())
print("Class distribution in test set:")
print(y_test.value_counts())

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply SMOTE to handle class imbalance only on the training set
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Ensure validation and test sets remain balanced
X_val, y_val = smote.fit_resample(X_val, y_val)
X_test, y_test = smote.fit_resample(X_test, y_test)

# Display class distribution after SMOTE
print("Class distribution in training set after SMOTE:")
print(pd.Series(y_train_smote).value_counts())
print("Class distribution in validation set after SMOTE:")
print(pd.Series(y_val).value_counts())
print("Class distribution in test set after SMOTE:")
print(pd.Series(y_test).value_counts())

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'Isolation Forest': IsolationForest()
}

# Define Meta-Classifiers (Ensemble)
meta_classifiers = {
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft'),
    'Stacking Classifier': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], final_estimator=GradientBoostingClassifier())
}

# Define Hybrid Models
hybrid_models = {
    'Hybrid RF+LGBM': StackingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('lgbm', LGBMClassifier(n_estimators=100))
    ], final_estimator=GradientBoostingClassifier()),
    'Hybrid XGB+CatBoost': StackingClassifier(estimators=[
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss')),
        ('cat', CatBoostClassifier(iterations=100, verbose=0))
    ], final_estimator=RandomForestClassifier())
}

# More Accurate NN Model
def create_accurate_nn():
    model = Sequential()
    model.add(Dense(128, input_dim=X_train_smote.shape[1], activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['Accurate NN'] = KerasClassifier(model=create_accurate_nn, epochs=100, batch_size=64, verbose=0, callbacks=[early_stopping])

# Combine Models, Meta-Classifiers, and Hybrid Models
all_models = {**models, **meta_classifiers, **hybrid_models}

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'AdaBoost': {'n_estimators': [50, 100, 200]},
    'Bagging': {'n_estimators': [10, 50, 100]},
    'Isolation Forest': {'n_estimators': [50, 100, 200]}
}

# Evaluation function with cross-validation
def evaluate_models_cv(X_train, y_train, X_val, y_val, X_test, y_test, n_splits=5):
    results = {}
    best_models = {}
    times = {}
    over_under_fitting = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], cv=cv, scoring='f1_weighted', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = cross_val_predict(best_model, X_train, y_train, cv=cv)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred, average='weighted'),
            'Recall': recall_score(y_train, y_train_pred, average='weighted'),
            'F1-score': f1_score(y_train, y_train_pred, average='weighted')
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred, average='weighted'),
            'Recall': recall_score(y_val, y_val_pred, average='weighted'),
            'F1-score': f1_score(y_val, y_val_pred, average='weighted')
        }

        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred, average='weighted'),
            'Recall': recall_score(y_test, y_test_pred, average='weighted'),
            'F1-score': f1_score(y_test, y_test_pred, average='weighted')
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = cross_val_predict(best_model, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba, average='weighted', multi_class='ovr')
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba, average='weighted', multi_class='ovr')
            test_metrics['ROC AUC'] = roc_auc_score(y_test, y_test_pred_proba, average='weighted', multi_class='ovr')

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics, 'Test': test_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")
        print(f"Test Metrics: {test_metrics}")

        # Overfitting and Underfitting check
        over_under_fitting.append((model_name, train_metrics['F1-score'], val_metrics['F1-score'], test_metrics['F1-score']))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times, over_under_fitting

# Evaluation without SMOTE
results_no_smote, best_models_no_smote, times_no_smote, over_under_fitting_no_smote = evaluate_models_cv(X_train, y_train, X_val, y_val, X_test, y_test)

# Evaluation with SMOTE
results_smote, best_models_smote, times_smote, over_under_fitting_smote = evaluate_models_cv(X_train_smote, y_train_smote, X_val, y_val, X_test, y_test)

# Print summary results
print("\nSummary Results (No SMOTE):")
for model_name, metrics in results_no_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(over_under_fitting, title):
    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1', 'Test_F1'])
    over_under_df['Train-Val Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']
    over_under_df['Train-Test Difference'] = over_under_df['Train_F1'] - over_under_df['Test_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Test_F1'], label='Test F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation vs Test F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Train-Val Difference'], label='Train-Val Difference')
    plt.bar(over_under_df['Model'], over_under_df['Train-Test Difference'], bottom=over_under_df['Train-Val Difference'], label='Train-Test Difference')
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train, Validation, and Test F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

plot_over_under_fitting(over_under_fitting_no_smote, 'Performance Comparison (No SMOTE)')
plot_over_under_fitting(over_under_fitting_smote, 'Performance Comparison (SMOTE)')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_no_smote, X_test, y_test, 'Test Set (No SMOTE)')
plot_confusion_matrices(best_models_smote, X_test, y_test, 'Test Set (SMOTE)')

# Pie Chart for Model Training Times
def plot_training_times_pie(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    times_df = times_df.sort_values('Time', ascending=False)
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times_pie(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_pie(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for Model Training Times
def plot_training_times_bar(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(12, 6))
    plt.bar(times_df['Model'], times_df['Time'], color='skyblue')
    plt.xticks(rotation=90)
    plt.title(f'Training Time for Each Model - {title}')
    plt.xlabel('Model')
    plt.ylabel('Training Time (seconds)')
    plt.grid(True)
    plt.show()

plot_training_times_bar(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_bar(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for All Metrics
def plot_all_metrics(results, title):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC AUC']
    phases = ['Train', 'Validation', 'Test']
    all_metrics = {metric: {phase: [] for phase in phases} for metric in metrics}

    for model_name, result in results.items():
        for phase in phases:
            for metric in metrics:
                if metric in result[phase]:
                    all_metrics[metric][phase].append((model_name, result[phase][metric]))

    fig, axes = plt.subplots(len(metrics), len(phases), figsize=(20, 25))
    fig.suptitle(title, fontsize=16)

    for i, metric in enumerate(metrics):
        for j, phase in enumerate(phases):
            metric_data = sorted(all_metrics[metric][phase], key=lambda x: x[1], reverse=True)
            model_names, values = zip(*metric_data)

            axes[i, j].barh(model_names, values, color='skyblue')
            axes[i, j].set_title(f'{phase} {metric}')
            axes[i, j].set_xlabel(metric)
            axes[i, j].invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

plot_all_metrics(results_no_smote, 'Performance Metrics (No SMOTE)')
plot_all_metrics(results_smote, 'Performance Metrics (SMOTE)')


# In[7]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

# Load dataset
file_path = 'C:\\Users\\kahra\\Desktop\\253k70k7.csv'  # Update this path to your data file
data = pd.read_csv(file_path)

# Initial exploration and visualization of raw data
print(f"Initial dataset size: {data.shape}")
print("Raw Data Sample:")
print(data.head())

plt.figure(figsize=(12, 6))
sns.histplot(data['cardio'], kde=False, bins=2)
plt.title('Distribution of Cardio (Target)')
plt.xlabel('Cardio')
plt.ylabel('Count')
plt.show()

# Count of positive and negative samples
print("Sample size before any processing:")
print(data['cardio'].value_counts())

# Data Preprocessing
## Handle missing values
data = data.fillna(data.median())
print("Missing values filled with median values.")

# Visualization of preprocessed data
print("Preprocessed Data Sample:")
print(data.head())

# Feature and Target Separation
X = data.drop(columns=['cardio'])
y = data['cardio']

# Train-Validation-Test split (80% training, 10% validation, 10% test) with stratification
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Display sample sizes
print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Display class distribution in train, validation, and test sets
print("Class distribution in training set:")
print(y_train.value_counts())
print("Class distribution in validation set:")
print(y_val.value_counts())
print("Class distribution in test set:")
print(y_test.value_counts())

# Preprocessing: scaling and imputation
numeric_features = X.select_dtypes(include=[np.number]).columns
categorical_features = X.select_dtypes(include=[object]).columns

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Apply SMOTE to handle class imbalance only on the training set
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Display class distribution after SMOTE
print("Class distribution in training set after SMOTE:")
print(pd.Series(y_train_smote).value_counts())

# Define Base Models
models = {
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(),
    'CatBoost': CatBoostClassifier(verbose=0),
    'Extra Trees Classifier': ExtraTreesClassifier(),
    'HistGradientBoosting': HistGradientBoostingClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'GaussianNB': GaussianNB(),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'MLP Classifier': MLPClassifier(max_iter=1000),
    'Voting Classifier': VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('xgb', XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'))
    ], voting='soft')
}

# Define a Deep Learning Model using Keras
def create_dnn():
    model = Sequential()
    model.add(Dense(128, input_dim=X_train_smote.shape[1], activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

models['Deep NN'] = KerasClassifier(model=create_dnn, epochs=100, batch_size=64, verbose=0, callbacks=[early_stopping])

# Combine Models
all_models = models

# Grids for hyperparameter tuning
param_grids = {
    'Random Forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'Gradient Boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'XGBoost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'LightGBM': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
    'CatBoost': {'iterations': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2]},
    'Extra Trees Classifier': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
    'AdaBoost': {'n_estimators': [50, 100, 200]},
    'Bagging': {'n_estimators': [10, 50, 100]},
    'K-Nearest Neighbors': {'n_neighbors': [5, 10, 20]},
    'MLP Classifier': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'alpha': [0.0001, 0.001, 0.01]},
    'Logistic Regression': {'C': [0.01, 0.1, 1, 10]}
}

# Evaluation function without cross-validation
def evaluate_models(X_train, y_train, X_val, y_val, X_test, y_test):
    results = {}
    best_models = {}
    times = {}

    plt.figure(figsize=(15, 10))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    for model_name, model in all_models.items():
        print(f"Evaluating {model_name}")
        start_time = time.time()

        if model_name in param_grids:
            grid_search = GridSearchCV(model, param_grids[model_name], scoring='f1_weighted', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
        else:
            best_model = model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time
        times[model_name] = elapsed_time

        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)

        train_metrics = {
            'Accuracy': accuracy_score(y_train, y_train_pred),
            'Precision': precision_score(y_train, y_train_pred, average='weighted'),
            'Recall': recall_score(y_train, y_train_pred, average='weighted'),
            'F1-score': f1_score(y_train, y_train_pred, average='weighted')
        }

        val_metrics = {
            'Accuracy': accuracy_score(y_val, y_val_pred),
            'Precision': precision_score(y_val, y_val_pred, average='weighted'),
            'Recall': recall_score(y_val, y_val_pred, average='weighted'),
            'F1-score': f1_score(y_val, y_val_pred, average='weighted')
        }

        test_metrics = {
            'Accuracy': accuracy_score(y_test, y_test_pred),
            'Precision': precision_score(y_test, y_test_pred, average='weighted'),
            'Recall': recall_score(y_test, y_test_pred, average='weighted'),
            'F1-score': f1_score(y_test, y_test_pred, average='weighted')
        }

        if hasattr(best_model, "predict_proba"):
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            y_val_pred_proba = best_model.predict_proba(X_val)[:, 1]
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]

            train_metrics['ROC AUC'] = roc_auc_score(y_train, y_train_pred_proba)
            val_metrics['ROC AUC'] = roc_auc_score(y_val, y_val_pred_proba)
            test_metrics['ROC AUC'] = roc_auc_score(y_test, y_test_pred_proba)

            # ROC curve for validation set
            fpr, tpr, _ = roc_curve(y_val, y_val_pred_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

        results[model_name] = {'Train': train_metrics, 'Validation': val_metrics, 'Test': test_metrics}
        best_models[model_name] = best_model

        print(f"Training {model_name} took {elapsed_time:.2f} seconds")
        print(f"Train Metrics: {train_metrics}")
        print(f"Validation Metrics: {val_metrics}")
        print(f"Test Metrics: {test_metrics}")

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    return results, best_models, times

# Evaluation without SMOTE
results_no_smote, best_models_no_smote, times_no_smote = evaluate_models(X_train, y_train, X_val, y_val, X_test, y_test)

# Evaluation with SMOTE
results_smote, best_models_smote, times_smote = evaluate_models(X_train_smote, y_train_smote, X_val, y_val, X_test, y_test)

# Print summary results
print("\nSummary Results (No SMOTE):")
for model_name, metrics in results_no_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

print("\nSummary Results (SMOTE):")
for model_name, metrics in results_smote.items():
    print(f"{model_name} - Train F1: {metrics['Train']['F1-score']:.4f}, Validation F1: {metrics['Validation']['F1-score']:.4f}, Test F1: {metrics['Test']['F1-score']:.4f}")

# Plot Overfitting and Underfitting
def plot_over_under_fitting(results, title):
    over_under_fitting = []
    for model_name, metrics in results.items():
        over_under_fitting.append((model_name, metrics['Train']['F1-score'], metrics['Validation']['F1-score'], metrics['Test']['F1-score']))

    over_under_df = pd.DataFrame(over_under_fitting, columns=['Model', 'Train_F1', 'Val_F1', 'Test_F1'])
    over_under_df['Train-Val Difference'] = over_under_df['Train_F1'] - over_under_df['Val_F1']
    over_under_df['Train-Test Difference'] = over_under_df['Train_F1'] - over_under_df['Test_F1']

    plt.figure(figsize=(14, 7))
    plt.plot(over_under_df['Model'], over_under_df['Train_F1'], label='Train F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Val_F1'], label='Validation F1', marker='o')
    plt.plot(over_under_df['Model'], over_under_df['Test_F1'], label='Test F1', marker='o')
    plt.xticks(rotation=90)
    plt.title(f'Model Performance (Train vs Validation vs Test F1) - {title}')
    plt.xlabel('Model')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(14, 7))
    plt.bar(over_under_df['Model'], over_under_df['Train-Val Difference'], label='Train-Val Difference')
    plt.bar(over_under_df['Model'], over_under_df['Train-Test Difference'], bottom=over_under_df['Train-Val Difference'], label='Train-Test Difference')
    plt.xticks(rotation=90)
    plt.title(f'Difference between Train, Validation, and Test F1 Score - {title}')
    plt.xlabel('Model')
    plt.ylabel('Difference in F1 Score')
    plt.legend()
    plt.grid()
    plt.show()

plot_over_under_fitting(results_no_smote, 'Performance Comparison (No SMOTE)')
plot_over_under_fitting(results_smote, 'Performance Comparison (SMOTE)')

# Confusion Matrices for All Models
def plot_confusion_matrices(best_models, X_test, y_test, title):
    models_per_row = 5
    n_models = len(best_models)
    n_rows = (n_models + models_per_row - 1) // models_per_row

    plt.figure(figsize=(20, 4 * n_rows))
    for i, (model_name, model) in enumerate(best_models.items()):
        y_test_pred = model.predict(X_test)
        conf_matrix = confusion_matrix(y_test, y_test_pred)
        plt.subplot(n_rows, models_per_row, i + 1)
        disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues, ax=plt.gca(), colorbar=False)
        plt.title(model_name)
    plt.tight_layout()
    plt.suptitle(f'Confusion Matrices - {title}', y=1.02)
    plt.show()

plot_confusion_matrices(best_models_no_smote, X_test, y_test, 'Test Set (No SMOTE)')
plot_confusion_matrices(best_models_smote, X_test, y_test, 'Test Set (SMOTE)')

# Pie Chart for Model Training Times
def plot_training_times_pie(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    times_df = times_df.sort_values('Time', ascending=False)
    plt.figure(figsize=(10, 8))
    plt.pie(times_df['Time'], labels=times_df['Model'], autopct='%1.1f%%', startangle=140)
    plt.title(f'Training Time Distribution - {title}')
    plt.axis('equal')
    plt.show()

plot_training_times_pie(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_pie(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for Model Training Times
def plot_training_times_bar(times, title):
    times_df = pd.DataFrame(list(times.items()), columns=['Model', 'Time'])
    plt.figure(figsize=(12, 6))
    plt.bar(times_df['Model'], times_df['Time'], color='skyblue')
    plt.xticks(rotation=90)
    plt.title(f'Training Time for Each Model - {title}')
    plt.xlabel('Model')
    plt.ylabel('Training Time (seconds)')
    plt.grid(True)
    plt.show()

plot_training_times_bar(times_no_smote, 'Model Training Times (No SMOTE)')
plot_training_times_bar(times_smote, 'Model Training Times (SMOTE)')

# Bar Chart for All Metrics
def plot_all_metrics(results, title):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC AUC']
    phases = ['Train', 'Validation', 'Test']
    all_metrics = {metric: {phase: [] for phase in phases} for metric in metrics}

    for model_name, result in results.items():
        for phase in phases:
            for metric in metrics:
                if metric in result[phase]:
                    all_metrics[metric][phase].append((model_name, result[phase][metric]))

    fig, axes = plt.subplots(len(metrics), len(phases), figsize=(20, 25))
    fig.suptitle(title, fontsize=16)

    for i, metric in enumerate(metrics):
        for j, phase in enumerate(phases):
            metric_data = sorted(all_metrics[metric][phase], key=lambda x: x[1], reverse=True)
            model_names, values = zip(*metric_data)

            axes[i, j].barh(model_names, values, color='skyblue')
            axes[i, j].set_title(f'{phase} {metric}')
            axes[i, j].set_xlabel(metric)
            axes[i, j].invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

plot_all_metrics(results_no_smote, 'Performance Metrics (No SMOTE)')
plot_all_metrics(results_smote, 'Performance Metrics (SMOTE)')


# In[ ]:




