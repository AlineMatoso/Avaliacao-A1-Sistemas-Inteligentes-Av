QUESTÃO 3 (1,0 ponto)
Black Friday Sales Dataset
https://www.kaggle.com/datasets/noopurbhatt/retail-black-friday-sales-dataset
Tarefa: Treinar um classificador de acordo com as discussões em sala de aula em um módulo de inferência para demonstrar o modelo treinado em funcionamento
O seu sistema inteligente deve:
indicar qual é a categoria de produto (product category) de acordo com a circunstância na qual uma venda ocorra;
indicar qual será a forma de pagamento (payment_method) mais provável de acordo com a circunstância da venda
indicar qual é o faixa etária (age_group) mais provável do comprador de acordo com a circunstância da venda;

Para todas as indicações acima, o seu sistema de demonstrar um grau de certeza, com base no score da classificação

Você deve demonstrar, para cada indicação do seu sistema inteligente:
        a)      O fluxo de procedimentos até o treinamento do modelo (pipeline);
        R. O pipeline foi estruturado para resolver um problema complexo de Multi-Target Classification. Foi aplicada a remoção de colunas com ruído (IDs e datas) para evitar Data Leakage. Devido à altíssima dimensionalidade do dataset (100k linhas), adotou-se uma amostragem estratificada para viabilizar o processamento. As variáveis independentes (circunstâncias) passaram por One-Hot Encoding e MinMaxScaler. Como o sistema deve prever três circunstâncias diferentes, a arquitetura separou o treinamento iterativo em três instâncias do algoritmo Random Forest Classifier. Para cada alvo, os dados sofreram rebalanceamento isolado utilizando o método SMOTE para garantir a representatividade justa das classes.
        b)      Acurácia global, acurácia por classes (use a matriz de confusão para tanto) e a medida f1-score;
        R. 

TREINAMENTO DO ALVO: product_category 

RESULTADOS PARA O ALVO: PRODUCT_CATEGORY

1. Matriz de Confusão:
[[ 327  140  272  126    0  188  125   12  260  111]
 [  22  260  582  161    0  116  247    1    9  163]
 [   4   50 1315   28    0    7  139    0    0   18]
 [  35  167  491  251    0  191  221    0   19  186]
 [  49    8    0   21  933   42   11  363  107   27]
 [ 125  167  350  191    0  286  199    6   52  185]
 [  14  161  743  110    0   59  374    0    4   96]
 [ 114   54   98   53   67   78   49  772  227   49]
 [ 245   94  223   93    2  162   82   64  505   91]
 [  38  191  499  198    0  200  216    3   17  199]]

2. Acurácia Global, Sensibilidade (Recall) e F1-Score:
                precision    recall  f1-score   support

   Accessories       0.34      0.21      0.26      1561
        Beauty       0.20      0.17      0.18      1561
         Books       0.29      0.84      0.43      1561
      Clothing       0.20      0.16      0.18      1561
   Electronics       0.93      0.60      0.73      1561
      Footwear       0.22      0.18      0.20      1561
     Groceries       0.22      0.24      0.23      1561
Home & Kitchen       0.63      0.49      0.55      1561
        Sports       0.42      0.32      0.37      1561
          Toys       0.18      0.13      0.15      1561

      accuracy                           0.33     15610
     macro avg       0.36      0.33      0.33     15610
  weighted avg       0.36      0.33      0.33     15610

3. Especificidade por Classe (Exigência do Exercício):
Classe 'Accessories': 0.9540
Classe 'Beauty': 0.9265
Classe 'Books': 0.7681
Classe 'Clothing': 0.9302
Classe 'Electronics': 0.9951
Classe 'Footwear': 0.9258
Classe 'Groceries': 0.9082
Classe 'Home & Kitchen': 0.9680
Classe 'Sports': 0.9505
Classe 'Toys': 0.9341
Treinando modelo definitivo para product_category...

TREINAMENTO DO ALVO: payment_method 

RESULTADOS PARA O ALVO: PAYMENT_METHOD

1. Matriz de Confusão:
[[481 403 411 426 426 424]
 [432 498 390 398 408 445]
 [458 408 464 424 412 405]
 [452 400 407 467 432 413]
 [459 444 401 442 405 420]
 [457 410 385 404 430 485]]

2. Acurácia Global, Sensibilidade (Recall) e F1-Score:
               precision    recall  f1-score   support

         Cash       0.18      0.19      0.18      2571
  Credit Card       0.19      0.19      0.19      2571
   Debit Card       0.19      0.18      0.18      2571
    Gift Card       0.18      0.18      0.18      2571
Mobile Wallet       0.16      0.16      0.16      2571
       PayPal       0.19      0.19      0.19      2571

     accuracy                           0.18     15426
    macro avg       0.18      0.18      0.18     15426
 weighted avg       0.18      0.18      0.18     15426

3. Especificidade por Classe (Exigência do Exercício):
Classe 'Cash': 0.8243
Classe 'Credit Card': 0.8394
Classe 'Debit Card': 0.8449
Classe 'Gift Card': 0.8371
Classe 'Mobile Wallet': 0.8360
Classe 'PayPal': 0.8361
Treinando modelo definitivo para payment_method...

TREINAMENTO DO ALVO: age_group 

RESULTADOS PARA O ALVO: AGE_GROUP

1. Matriz de Confusão:
[[684 563 552 628 615]
 [596 606 563 650 627]
 [628 608 569 618 619]
 [619 629 585 578 631]
 [630 622 580 623 587]]

2. Acurácia Global, Sensibilidade (Recall) e F1-Score:
              precision    recall  f1-score   support

       18-25       0.22      0.22      0.22      3042
       26-35       0.20      0.20      0.20      3042
       36-45       0.20      0.19      0.19      3042
       46-55       0.19      0.19      0.19      3042
         56+       0.19      0.19      0.19      3042

    accuracy                           0.20     15210
   macro avg       0.20      0.20      0.20     15210
weighted avg       0.20      0.20      0.20     15210

3. Especificidade por Classe (Exigência do Exercício):
Classe '18-25': 0.7968
Classe '26-35': 0.8010
Classe '36-45': 0.8126
Classe '46-55': 0.7930
Classe '56+': 0.7952


        c)       O funcionamento do sistema inteligente inficando categoria do produto, forma de pagamento e faixa etária
        R. O módulo de inferência foi desenvolvido isolando os dados de teste dos artefatos de treinamento (via pickle). O sistema lê um vetor de características ambientais ('circunstâncias'), alinha rigidamente o tensor de entrada usando Reindexing para evitar quebra de matriz, e submete os mesmos dados aos três algoritmos independentes. Cumprindo a exigência do escopo, além da predição pontual, o sistema extrai o vetor de probabilidades utilizando .predict_proba() para expor estatisticamente o grau de certeza do sistema na inferência, como demonstrado na execução do arquivo em anexo.

Medidas de acurácia a serem computadas e demonstradas
Acurácia global
Especificidade
Sensibilidade
F1-Score