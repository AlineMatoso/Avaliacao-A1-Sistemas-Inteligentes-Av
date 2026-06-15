import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report
import pickle

# Leitura dos dados
dados = pd.read_csv('retail_black_friday_sales_100k.csv')

# Fazer o processamento por amostragem para nao travar o not
dados_amostra = dados.sample(n=15000, random_state=42)

# Colunas de identificação e datas não servem para Machine Learning (Data Leakage / Ruído)
colunas_inuteis = ['transaction_id', 'customer_id', 'product_id', 'purchase_date']
dados_limpos = dados_amostra.drop(columns=[col for col in colunas_inuteis if col in dados_amostra.columns])

# Definindo os 3 targets
alvos = ['product_category', 'payment_method', 'age_group']

# As "circunstâncias da venda" (X) são todas as outras colunas que sobram
X_raw = dados_limpos.drop(columns=alvos)

# Mapeando colunas dinamicamente
colunas_categoricas = X_raw.select_dtypes(include=['object', 'category']).columns.tolist()
colunas_numericas = X_raw.select_dtypes(include=['int64', 'float64']).columns.tolist()

# tratamento das colunas categóricas com get_dummies
X_cat = pd.get_dummies(X_raw[colunas_categoricas], drop_first=True)

# tratamento das colunas numericas
scaler = MinMaxScaler()
X_num = pd.DataFrame(scaler.fit_transform(X_raw[colunas_numericas]), columns=colunas_numericas, index=X_raw.index)

X_tratado = pd.concat([X_num, X_cat], axis=1)

# função para calculo das métricas
def demonstrar_metricas(y_true, y_pred, nome_alvo):
    print(f"RESULTADOS PARA O ALVO: {nome_alvo.upper()}")
    
    cm = confusion_matrix(y_true, y_pred)
    classes = np.unique(y_true)
    
    print("\n1. Matriz de Confusão:")
    print(cm)
    
    print("\n2. Acurácia Global, Sensibilidade (Recall) e F1-Score:")
    print(classification_report(y_true, y_pred, zero_division=0))
    
    print("3. Especificidade por Classe (Exigência do Exercício):")
    for i, classe in enumerate(classes):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fn + fp)
        
        # Fórmula matemática da especificidade: Verdadeiros Negativos / (Verdadeiros Negativos + Falsos Positivos)
        especificidade = tn / (tn + fp) if (tn + fp) > 0 else 0
        print(f"Classe '{classe}': {especificidade:.4f}")

# Verificacao dos tres modelos
# Random Forest com parâmetros fixos otimizados para velocidade
modelo_base = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

modelos_treinados = {}

for alvo in alvos:
    print(f"\nTREINAMENTO DO ALVO: {alvo} \n")
    y = dados_limpos[alvo]
    
    # Tratando desbalanceamento específico de cada alvo
    smote = SMOTE(random_state=42, k_neighbors=2)
    X_treino_final, y_treino_final = smote.fit_resample(X_tratado, y)
    
    # Validação Cruzada para extrair as métricas limpas
    y_pred_cv = cross_val_predict(modelo_base, X_treino_final, y_treino_final, cv=kf)
    demonstrar_metricas(y_treino_final, y_pred_cv, alvo)
    
    # Treinamento Final
    print(f"Treinando modelo definitivo para {alvo}...")
    modelo_final = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    modelo_final.fit(X_treino_final, y_treino_final)
    
    modelos_treinados[alvo] = modelo_final

print(f"Tudo certo ate aqui, salvar modelos.")

# Salvando os modelos
# Salva o scaler
pickle.dump(scaler, open('scaler_black_friday.pkl', 'wb'))

# Salva os 3 modelos que estão no dicionário
for alvo, modelo in modelos_treinados.items():
    pickle.dump(modelo, open(f'modelo_{alvo}.pkl', 'wb'))

# Salva a estrutura exata das colunas para a inferência não quebrar
pickle.dump(X_tratado.columns.tolist(), open('colunas_treino_bf.pkl', 'wb'))