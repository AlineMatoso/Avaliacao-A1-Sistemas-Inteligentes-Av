import pandas as pd
import pickle

# abrindo os arquivos

modelo = pickle.load(open('modelo_heart_failure.pkl', 'rb'))
scaler = pickle.load(open('scaler_heart_failure.pkl', 'rb'))

# cadastrando um novo paciente. 
# colunas da base ja sem o tempo de acompanhamento
colunas_originais = [
    'age', 'anaemia', 'creatinine_phosphokinase', 'diabetes', 
    'ejection_fraction', 'high_blood_pressure', 'platelets', 
    'serum_creatinine', 'serum_sodium', 'sex', 'smoking'
]

nova_instancia = [65, '1', 250, '0', 35, '1', 275000, 1.3, 136, '1', '0']

# altera a lista para dataframe
df_novo = pd.DataFrame([nova_instancia], columns=colunas_originais)

# separando as colunas novamente para fazer o tratamento dos dados

colunas_numericas = ['age', 'creatinine_phosphokinase', 'ejection_fraction', 'platelets', 'serum_creatinine', 'serum_sodium']
colunas_categoricas = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']

# tratando os dados categóricos, primeiro garante que sejam string para poder tratar com get_dummies

df_novo[colunas_categoricas] = df_novo[colunas_categoricas].astype(str)
df_categoricos = pd.get_dummies(df_novo[colunas_categoricas], drop_first=True)

# normalização dos dados numericos

df_numericos = pd.DataFrame(
    scaler.transform(df_novo[colunas_numericas]), 
    columns=colunas_numericas
)

# junta as colunas novamente
df_tratado = pd.concat([df_numericos, df_categoricos], axis=1)

# Mapeamento exato das colunas que foram geradas no treinamento após o drop_first=True
colunas_treino = [
    'age', 'creatinine_phosphokinase', 'ejection_fraction', 'platelets', 
    'serum_creatinine', 'serum_sodium', 'anaemia_1', 'diabetes_1', 
    'high_blood_pressure_1', 'sex_1', 'smoking_1'
]

# garante a ordem exata das colunas e preenche com 0 caso alguma coluna dummy falte
df_final = df_tratado.reindex(columns=colunas_treino, fill_value=0)

# inferencia

resultado = modelo.predict(df_final)
probabilidades = modelo.predict_proba(df_final)

# Exibição dos Resultados na tela

if resultado[0] == 1:
    print(" Diagnóstico: ALTO RISCO de insuficiência cardíaca (Grupo 1)")
else:
    print(" Diagnóstico: BAIXO RISCO / Estável (Grupo 0)")

print(f" Probabilidade de pertencer ao Grupo 0: {probabilidades[0][0] * 100:.2f}%")
print(f" Probabilidade de pertencer ao Grupo 1: {probabilidades[0][1] * 100:.2f}%")
