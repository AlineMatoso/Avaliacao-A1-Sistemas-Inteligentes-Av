import pandas as pd
import numpy as np 
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV, cross_val_predict
from imblearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, classification_report
import pickle

# exibicao metricas
def demonstrar_metricas(y_true, y_pred, nome_projeto):
    print(f" MÉTRICAS EXIGIDAS: {nome_projeto.upper()}")

    cm = confusion_matrix(y_true, y_pred)
    classes = np.unique(y_true)
    
    print("\n1. Matriz de Confusão:")
    print(cm)
    
    print("\n2. Acurácia Global, Sensibilidade (Recall) e F1-Score:")
    print(classification_report(y_true, y_pred, zero_division=0))
    
    print("3. Especificidade por Classe:")
    for i, classe in enumerate(classes):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fn + fp)
        
        especificidade = tn / (tn + fp) if (tn + fp) > 0 else 0
        print(f"Classe '{classe}': {especificidade:.4f}")


# leitura de dados

dados = pd.read_csv('heart_failure_clinical_records_dataset.csv')

# 2. Remover colunas inuteis
# A coluna 'time' é o período de acompanhamento. Se usarmos ela, o modelo "trapaceia" (Data Leakage).
dados_limpos = dados.drop(columns=['time'])

# 3. Separar as colunas entre atributos e classe
X = dados_limpos.drop(columns=['DEATH_EVENT'])
y = dados_limpos['DEATH_EVENT']

# 4. Separar colunas numéricas e categóricas
colunas_categoricas = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']
colunas_numericas = ['age', 'creatinine_phosphokinase', 'ejection_fraction', 'platelets', 'serum_creatinine', 'serum_sodium']

# 5. Tratar os dados categóricos com get_dummies
X[colunas_categoricas] = X[colunas_categoricas].astype(str)
X_categorico = pd.get_dummies(X[colunas_categoricas], drop_first=True)

# 6. Normalização dos dados numéricos (com MinMaxScaler)
scaler = MinMaxScaler()
X_numerico = pd.DataFrame(scaler.fit_transform(X[colunas_numericas]), columns=colunas_numericas, index=X.index)

# 7. Juntar todos os dados novamente
X_tratado = pd.concat([X_numerico, X_categorico], axis=1)

# 8. Comparação de modelos
modelos = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'Regressão Logística': LogisticRegression(max_iter=1000, random_state=42),
    'SVC': SVC(probability=True, random_state=42)
}

# 9. Cross validation (Configuração)
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

melhor_pontuacao = 0
melhor_nome = ""
modelo_base_vencedor = None

print("\n Avaliacao dos modelos \n")

for nome, modelo in modelos.items():
    # 10. Smote (Criando o Pipeline para não vazar dados no CV)
    pipeline_atual = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('classificador', modelo)
    ])
    
    cv_resultados = cross_validate(
        pipeline_atual, 
        X_tratado, 
        y, 
        cv=kf, 
        scoring=['roc_auc', 'accuracy', 'f1'] 
    )
    
    roc_auc_medio = np.mean(cv_resultados['test_roc_auc'])
    acuracia_media = np.mean(cv_resultados['test_accuracy'])
    f1_medio = np.mean(cv_resultados['test_f1'])
    
    print(f"{nome}ROC-AUC: {roc_auc_medio:.4f} | Acurácia: {acuracia_media:.4f} | F1: {f1_medio:.4f}")

    # 11. Validar o melhor modelo e salvar em uma nova variavel
    if roc_auc_medio > melhor_pontuacao:
        melhor_pontuacao = roc_auc_medio
        melhor_nome = nome
        modelo_base_vencedor = modelo

print(f"\nMelhor modelo selecionado: {melhor_nome.upper()} (ROC-AUC: {melhor_pontuacao:.4f})")

# Treinamento final
print(f"\nAplicando Hiperparametrização no {melhor_nome}...")

if melhor_nome in ['Random Forest', 'Gradient Boosting']:
    parametros_busca = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [None, 5, 10, 15],
        'min_samples_split': [2, 5, 10]
    }
elif melhor_nome == 'Regressão Logística':
    parametros_busca = {'C': [0.01, 0.1, 1, 10], 'solver': ['liblinear', 'lbfgs']}
else: 
    parametros_busca = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}

smote_final = SMOTE(random_state=42)
X_treino_final, y_treino_final = smote_final.fit_resample(X_tratado, y)

busca = RandomizedSearchCV(
    estimator=modelo_base_vencedor,
    param_distributions=parametros_busca,
    n_iter=10, 
    cv=kf,
    scoring='roc_auc',
    random_state=42,
    n_jobs=-1
)

busca.fit(X_treino_final, y_treino_final)
melhor_modelo_tunado = busca.best_estimator_

print(f"Melhores parâmetros encontrados: {busca.best_params_}")

# metricas exigidas
pipeline_validacao = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('classificador', melhor_modelo_tunado)
])
y_pred_cv = cross_val_predict(pipeline_validacao, X_tratado, y, cv=kf)
demonstrar_metricas(y, y_pred_cv, "Heart Failure Dataset")

# 13. Treinamento final
print("\nTreinando o modelo final com os melhores parâmetros...")
melhor_modelo_tunado.fit(X_treino_final, y_treino_final)

# 14. Salvar o modelo vencedor
pickle.dump(melhor_modelo_tunado, open('modelo_heart_failure.pkl', 'wb'))
pickle.dump(scaler, open('scaler_heart_failure.pkl', 'wb'))
    
print("Processo concluído com sucesso!")