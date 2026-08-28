# Reconhecimento Facial com Dlib e KNN

Projeto de reconhecimento facial desenvolvido utilizando **Dlib**, **Python**, **NumPy**, **Scikit-learn** e **Pillow**. O objetivo é montar uma base de dados com imagens de duas pessoas, gerar descritores faciais, treinar um classificador KNN e avaliar a acurácia do reconhecimento.

## 🎯 Objetivos

* Montar uma base de dados com imagens de duas pessoas;
* Gerar descritores faciais utilizando **Dlib**;
* Treinar um classificador **KNN (K-Nearest Neighbors)**;
* Avaliar a acurácia do reconhecimento no conjunto de teste;
* Ajustar os parâmetros do classificador caso a acurácia não atinja **80%**.

## 🛠️ Tecnologias utilizadas

* Python
* Dlib
* NumPy
* Scikit-learn
* Pillow
* KNN (K-Nearest Neighbors)

## 📁 Estrutura do projeto

```text
.
├── faces/
│   ├── train/
│   │   ├── Angela_Bassett/
│   │   └── Bill_Clinton/
│   └── test/
│       ├── imagens de teste
│
├── shape_predictor_68_face_landmarks.dat
├── dlib_face_recognition_resnet_model_v1.dat
├── reconhecimento_facial.py
└── README.md
```

## 📦 Modelos do Dlib

Os arquivos de modelo necessários para execução do projeto são:

* `shape_predictor_68_face_landmarks.dat`
* `dlib_face_recognition_resnet_model_v1.dat`

> **Nota:** Os arquivos `.dat` não estão incluídos neste repositório devido ao limite de upload do SIG/UEMA. Para executar o projeto, baixe manualmente os modelos pelos links informados no arquivo `.txt` disponibilizado na pasta compactada ou no link presente no comentário do SIG.

Após o download, coloque os arquivos `.dat` na raiz do projeto.

## 🔧 Instalação

Instale as dependências necessárias:

```bash
pip install dlib numpy scikit-learn pillow
```

Dependendo do ambiente utilizado, a instalação do `dlib` pode exigir ferramentas adicionais de compilação.

## 🧠 Funcionamento

O projeto utiliza o Dlib para realizar três etapas principais:

1. **Detecção da face:** identifica as faces presentes nas imagens.
2. **Extração dos pontos faciais:** utiliza o modelo `shape_predictor_68_face_landmarks.dat`.
3. **Geração do descritor facial:** utiliza o modelo `dlib_face_recognition_resnet_model_v1.dat` para gerar uma representação numérica da face.

Os descritores são então utilizados para treinar um classificador **KNN**, que realiza o reconhecimento das pessoas presentes nas imagens de teste.

## 📊 Treinamento

O conjunto de treinamento gerou:

```text
Total de descritores de treino: 10
```

O classificador utilizado foi:

```python
knn = KNeighborsClassifier(
    n_neighbors=3,
    metric='euclidean'
)

knn.fit(train_descriptors, train_labels)
```

Resultado:

```text
Treinamento do KNN concluído!
```

## 🧪 Conjunto de teste

Foram processados:

```text
Total de descritores de teste: 21
```

As imagens de teste são classificadas pelo KNN e comparadas com os rótulos verdadeiros para calcular a acurácia utilizando `accuracy_score`.

## 📈 Avaliação

A acurácia é calculada da seguinte maneira:

```python
predicted_labels = knn.predict(test_descriptors)

accuracy = accuracy_score(
    test_true_labels,
    predicted_labels
)

print(f"Acurácia obtida: {accuracy*100:.2f}%")
```

O projeto considera **80% de acurácia** como o valor mínimo esperado.

Caso a acurácia seja inferior a 80%, devem ser testados diferentes valores para `n_neighbors` do KNN, buscando melhorar o desempenho do reconhecimento.

```python
if accuracy < 0.8:
    print("Acurácia menor que 80%. Teste outros valores para 'n_neighbors' em KNN.")
else:
    print("Acurácia satisfatória (maior ou igual a 80%).")
```

## 💻 Principais bibliotecas

```python
import dlib
import numpy as np
import os

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from PIL import Image
```

## 👥 Pessoas utilizadas

A base de dados utilizada no projeto contém imagens de:

* **Angela Bassett**
* **Bill Clinton**

As imagens foram divididas entre conjuntos de **treinamento** e **teste**.

## 📚 Contexto acadêmico

Projeto desenvolvido como atividade acadêmica relacionada à área de **Visão Computacional e Reconhecimento Facial**.

O trabalho aborda conceitos de:

* Detecção facial;
* Reconhecimento facial;
* Extração de características;
* Descritores faciais;
* Aprendizado supervisionado;
* Classificação utilizando KNN;
* Avaliação de acurácia.

## 🚀 Execução

Depois de instalar as dependências e adicionar os modelos `.dat`, execute o script principal:

```bash
python reconhecimento_facial.py
```

O programa irá:

1. Carregar as imagens de treinamento;
2. Detectar as faces;
3. Gerar os descritores faciais;
4. Treinar o KNN;
5. Processar as imagens de teste;
6. Realizar as classificações;
7. Calcular e apresentar a acurácia do reconhecimento.
