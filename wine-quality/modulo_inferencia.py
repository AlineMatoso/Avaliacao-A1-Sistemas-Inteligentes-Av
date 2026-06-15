import pandas as pd
import pickle

# Carregar os dados
try:
    modelo = pickle.load(open('melhor_modelo_tunado.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))
except FileNotFoundError:
    print("Erro: Arquivos .pkl não encontrados.")
    exit()

# Criar um novo vinho
colunas_originais = [
    'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
    'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
    'pH', 'sulphates', 'alcohol', 'tipo'
]

# Dados do novo vinho
nova_instancia = [7.0, 0.27, 0.36, 20.7, 0.045, 45.0, 170.0, 1.001, 3.0, 0.45, 8.8, 'branco']
df_novo = pd.DataFrame([nova_instancia], columns=colunas_originais)

# Separar dados numericos e categóricos
colunas_numericas = [
    'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
    'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
    'pH', 'sulphates', 'alcohol'
]
colunas_categoricas = ['tipo']

# tratamento dos dados categoricos com get_dummies
df_novo[colunas_categoricas] = df_novo[colunas_categoricas].astype(str)
df_categoricos = pd.get_dummies(df_novo[colunas_categoricas], drop_first=True)

# normalizacao dos dados numericos
df_numericos = pd.DataFrame(
    scaler.transform(df_novo[colunas_numericas]), 
    columns=colunas_numericas
)

# junta tudo novamente
df_tratado = pd.concat([df_numericos, df_categoricos], axis=1)

# alinha as colunas para o treinamento do novo vinho
# Como 'branco' virou 'tipo_branco' no get_dummies ou sumiu (se drop_first), precisamos alinhar:
colunas_treino = colunas_numericas + ['tipo_tinto'] 
df_final = df_tratado.reindex(columns=colunas_treino, fill_value=0)

# previsao do novo modelo
resultado = modelo.predict(df_final)


print("\n         AVALIAÇÃO DO VINHO:         \n")

print(f" Nota de Qualidade Prevista (Classe): {resultado[0]}\n")
