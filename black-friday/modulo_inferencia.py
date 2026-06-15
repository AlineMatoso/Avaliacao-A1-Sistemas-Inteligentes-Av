import pandas as pd
import pickle
import numpy as np

# Carregar os arquivos salvos no treinamentos
try:
    scaler = pickle.load(open('scaler_black_friday.pkl', 'rb'))
    colunas_treino = pickle.load(open('colunas_treino_bf.pkl', 'rb'))
    
    modelo_categoria = pickle.load(open('modelo_product_category.pkl', 'rb'))
    modelo_pagamento = pickle.load(open('modelo_payment_method.pkl', 'rb'))
    modelo_idade = pickle.load(open('modelo_age_group.pkl', 'rb'))
except FileNotFoundError:
    print("Erro: Treine o modelo primeiro para gerar os arquivos .pkl.")
    exit()

# Cadastro nova instancia
dados_venda = {
    'gender': ['Male'],
    'city': ['New York'],
    'customer_segment': ['Loyal'],
    'original_price': [269.17],
    'discount_pct': [30],
    'final_price': [188.42],
    'quantity': [1],
    'purchase_amount': [188.42],
    'purchase_hour': [10],
    'is_weekend': [0],
    'is_black_friday': [1]
}
df_novo = pd.DataFrame(dados_venda)

# TRATAMENTO
colunas_categoricas = df_novo.select_dtypes(include=['object']).columns.tolist()
colunas_numericas = df_novo.select_dtypes(include=['float64', 'int64']).columns.tolist()

df_novo[colunas_categoricas] = df_novo[colunas_categoricas].astype(str)
df_cat = pd.get_dummies(df_novo[colunas_categoricas], drop_first=True)

if colunas_numericas:
    df_num = pd.DataFrame(scaler.transform(df_novo[colunas_numericas]), columns=colunas_numericas)
    df_tratado = pd.concat([df_num, df_cat], axis=1)
else:
    df_tratado = df_cat

# fixando alinhamento das colunas
df_final = df_tratado.reindex(columns=colunas_treino, fill_value=0)

# inferencia do novo cadastro com certeza sobre predicao
def prever_e_mostrar(modelo, nome_alvo, df):
    predicao = modelo.predict(df)[0]
    probabilidades = modelo.predict_proba(df)[0]
    certeza_maxima = np.max(probabilidades) * 100
    
    print(f"\n{nome_alvo}: {predicao} (Grau de Certeza: {certeza_maxima:.2f}%)\n")


print("\n     ANÁLISE DE CIRCUNSTÂNCIA DA VENDA (BLACK FRIDAY)     \n")
prever_e_mostrar(modelo_categoria, "Categoria do Produto", df_final)
prever_e_mostrar(modelo_pagamento, "Método de Pagamento Mais Provável", df_final)
prever_e_mostrar(modelo_idade, "Faixa Etária Esperada", df_final)
