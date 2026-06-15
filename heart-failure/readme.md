
## Etapas
1. Leitura do data set
2. Remover colunas inuteis
3. Separar as colunas entre atributos e classe
4. Separar colunas numéricas e categóricas
5. Tratar os dados categóricos com get_dummies
6. Normalização dos dados numéricos (com MinMaxScaller)
7. Juntar todos os dados novamente
8. Agora, se precisar vamos fazer comparação de modelos
9. Cross validation
10. Smote
11. Depois de validar o melhor modelo, salva ele em uma nova variavel.
12. Hiperparametros
13. Usa o melhor modelo salvo para fazer o treinamento.
14. Salvar o modelo vencedor.

### Exercicio

QUESTÃO 1 (1,0 ponto)
Heart Failure
https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records
Os dados contem informações sobre pacientes de cardiologia.
Tarefa: Treinar um sistema inteligente que receba os dados de um paciente desconhecido e indique a qual grupo esse paciente pertente (ou é similar).
Você deve:
        a)       Justificar a escolhar do metaestimador
        R. Fiz uma comparação entre 4 modelos para saber qual teria a melhor acuracia para dar seguimento no treinamento da base e salvar o modelo. 
        b)      Demonstrar todos os procedimentos de pré processamento
        R. Serparei a analise em etapas númeradas. OK
        c)       Demonstrar a inferência funcionando
        R. Procedmento realizado no módulo de inferência. 

Atenção: A base possui informações binárias que requerem que você analise melhor como essas informações serão tratadas.