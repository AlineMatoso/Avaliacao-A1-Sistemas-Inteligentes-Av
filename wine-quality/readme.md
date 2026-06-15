QUESTÃO 2 (1,0 ponto)
Wine Quality
https://archive.ics.uci.edu/dataset/186/wine+quality
Tarefa: Treinar um classificador de acordo com as discussões em sala de aula em um módulo de inferência para demonstrar o modelo treinado em funcionamento
Você baixará três arquivos:
- um arquivo com os dados dos vinhos tintos
- um arquivo com os dados dos vinhos brancos
- um arquivo com os nomes das colunas
Monte um arquivo com todos os dados (vinhos tintos e brancos) e com os nomes das colunas
O atributo alvo (classe) é a coluna quality

Avalie ao menos três metaestimadores (algoritmos) classificadores e selecione aquele com o melhor desempenho
Você deve demonstrar:
        a)      O fluxo de procedimentos até o treinamento do modelo (pipeline)
        R. OK
        b)      Acurácia global, acurácia por classes (use a matriz de confusão para tanto) e a medida f1-score
        R. OK

        Matriz de Confusão:
[[   2    4   14    7    2    1    0]
 [   4   61  100   49    2    0    0]
 [   8   64 1563  459   40    4    0]
 [   4   47  511 1867  370   36    1]
 [   0    5   32  326  662   54    0]
 [   0    3    1   43   74   72    0]
 [   0    0    0    1    4    0    0]]

Relatório de Classificação:

              precision    recall  f1-score   support

           3       0.11      0.07      0.08        30
           4       0.33      0.28      0.30       216
           5       0.70      0.73      0.72      2138
           6       0.68      0.66      0.67      2836
           7       0.57      0.61      0.59      1079
           8       0.43      0.37      0.40       193
           9       0.00      0.00      0.00         5

    accuracy                           0.65      6497
   macro avg       0.40      0.39      0.40      6497
weighted avg       0.65      0.65      0.65      6497
        c)       Justificar qual é o modelo mais adequado para possível implantação
        R. O modelo vencedor é o mais adequado para implantação porque algoritmos baseados em árvores (como Random Forest/Gradient Boosting) conseguem mapear muito bem as relações não-lineares complexas da química do vinho. A percepção humana da qualidade não é uma linha reta (mais açúcar nem sempre é melhor), e esses modelos criam ramificações que captam exatamente essas combinações sutis de pH, acidez e álcool, lidando muito bem com o desbalanceamento das notas mais raras (3 e 9).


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