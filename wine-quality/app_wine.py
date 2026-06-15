import pandas as pd
import numpy as np 
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV, cross_val_predict
from imblearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, classification_report
import pickle

# exibicao metricas
def demonstrar_metricas(y_true, y_pred, nome_projeto):
    print(f" MÉTRICAS: {nome_projeto.upper()}")
    
    cm = confusion_matrix(y_true, y_pred)
    classes = np.unique(y_true)
    
    print("\n1. Matriz de Confusão:")
    print(cm)
    
    print("\n2. Acurácia Global, Sensibilidade (Recall) e F1-Score:")
    print(classification_report(y_true, y_pred, zero_division=0))
    
    print("3. Especificidade por Classe:\n")
    for i, classe in enumerate(classes):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fn + fp)
        
        especificidade = tn / (tn + fp) if (tn + fp) > 0 else 0
        print(f"Classe '{classe}': {especificidade:.4f}")

# leitura dos arquivos
vinhos_tintos = pd.read_csv('winequality-red.csv', sep=';')
vinhos_brancos = pd.read_csv('winequality-white.csv', sep=';')

# Adicionamos uma coluna para saber qual é o tipo do vinho antes de juntar
vinhos_tintos['tipo'] = 'tinto'
vinhos_brancos['tipo'] = 'branco'

# Juntamos tudo num único dataset
dados = pd.concat([vinhos_tintos, vinhos_brancos], ignore_index=True)

# Salva em um novo dataset
dados.to_csv('winequality-dataset-completo.csv', sep=';', index=False)
print("\n Arquivo salvo.")

# Remover colunas inúteis
print("\n Baseado no dicionário de dados, não há colunas para serem removidas.")
dados_limpos = dados.copy()

# Separar as colunas entre atributos e classe
X = dados_limpos.drop(columns=['quality'])
y = dados_limpos['quality']

# Separar colunas numéricas e categóricas
colunas_categoricas = ['tipo']
colunas_numericas = [
    'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
    'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
    'pH', 'sulphates', 'alcohol'
]

# Tratar os dados categóricos com get_dummies
X_categorico = pd.get_dummies(X[colunas_categoricas], drop_first=True)

# Normalização dos dados numéricos (com MinMaxScaler)
scaler = MinMaxScaler()
X_numerico = pd.DataFrame(scaler.fit_transform(X[colunas_numericas]), columns=colunas_numericas, index=X.index)

# Juntar todos os dados novamente
X_tratado = pd.concat([X_numerico, X_categorico], axis=1)

# Comparação de modelos
modelos = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'SVC': SVC(probability=True, random_state=42)
}

# 9. Cross validation (Configuração)
# Usando n_splits=3 pois algumas qualidades de vinho (ex: nota 9) têm pouquíssimos exemplos
kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
melhor_pontuacao = 0
melhor_nome = ""
modelo_base_vencedor = None

print("\n Comparando modelos. \n")

for nome, modelo in modelos.items():
    
    # Smote
    # k_neighbors=2 é usado aqui porque algumas classes raras têm menos de 5 amostras
    pipeline_atual = Pipeline([
        ('smote', SMOTE(random_state=42, k_neighbors=2)),
        ('classificador', modelo)
    ])
    
    # O scoring mudou um pouco pois é um problema MULTICLASSE (notas de 3 a 9)
    cv_resultados = cross_validate(
        pipeline_atual, 
        X_tratado, 
        y, 
        cv=kf, 
        scoring=['accuracy', 'f1_weighted'] 
    )
    
    acuracia_media = np.mean(cv_resultados['test_accuracy'])
    f1_medio = np.mean(cv_resultados['test_f1_weighted'])
    
    print(f"{nome} Acurácia: {acuracia_media:.4f} | F1-Weighted: {f1_medio:.4f}\n")

    # Validar o melhor modelo e salvar em uma nova variavel
    if f1_medio > melhor_pontuacao:
        melhor_pontuacao = f1_medio
        melhor_nome = nome
        modelo_base_vencedor = modelo

print(f"\nMelhor modelo selecionado: {melhor_nome.upper()} (F1: {melhor_pontuacao:.4f})\n")

# Hiperparametros
print(f"\nAplicando Hiperparametrização no {melhor_nome}...\n")

if melhor_nome in ['Random Forest', 'Gradient Boosting']:
    parametros_busca = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }
else: 
    parametros_busca = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}

smote_final = SMOTE(random_state=42, k_neighbors=2)
X_treino_final, y_treino_final = smote_final.fit_resample(X_tratado, y)

busca = RandomizedSearchCV(
    estimator=modelo_base_vencedor,
    param_distributions=parametros_busca,
    n_iter=5, # Reduzido para rodar mais rápido
    cv=kf,
    scoring='f1_weighted',
    random_state=42,
    n_jobs=-1
)

busca.fit(X_treino_final, y_treino_final)
melhor_modelo_tunado = busca.best_estimator_

# Extraindo valores
print("\n Extraindo valores\n")
pipeline_validacao = Pipeline([
    ('smote', SMOTE(random_state=42, k_neighbors=2)),
    ('classificador', melhor_modelo_tunado)
])
y_pred_cv = cross_val_predict(pipeline_validacao, X_tratado, y, cv=kf)

# exibicao metricas
demonstrar_metricas(y, y_pred_cv, "Wine Quality Dataset")


# Treinamento final
melhor_modelo_tunado.fit(X_treino_final, y_treino_final)

# Salvar o modelo vencedor e o scaler
pickle.dump(melhor_modelo_tunado, open('melhor_modelo_tunado.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))