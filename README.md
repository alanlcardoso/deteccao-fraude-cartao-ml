# Detecção de Fraude em Cartão de Crédito com Machine Learning

Projeto de classificação em Python para identificar transações fraudulentas em um cenário fortemente desbalanceado, comparando modelos pelas métricas corretas (Recall, Precisão, F1 e curva Precisão-Recall) e explicando as decisões com SHAP.

- **Notebook no Google Colab:** [Abrir no Colab](https://colab.research.google.com/drive/1X01KXjztorfJC_8FoK_ubDmDkqn50E09?usp=sharing)
- **Dataset (lido direto via URL, não versionado por passar de 100 MB):** `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

---

## 1. O Problema e por que a Acurácia Engana

Na base de transações de cartão de crédito:
- **~99,83%** das transações são normais (`Class = 0`).
- Apenas **~0,17%** são fraudes (`Class = 1`).
- As variáveis `V1` a `V28` são componentes transformados por **PCA** para proteção de privacidade, além de `Time` (tempo) e `Amount` (valor).

Em um problema tão desbalanceado, um modelo que responde *"não é fraude"* para todas as transações atinge cerca de **99,8% de acurácia**, mas tem **0% de Recall** na classe de fraude — ou seja, não resolve o problema de negócio.

Por isso, a avaliação foca na **classe 1 (fraude)**:
- **Recall (Sensibilidade):** das fraudes reais, quantas o modelo conseguiu capturar (reduz prejuízo financeiro).
- **Precisão:** das transações sinalizadas como fraude, quantas eram realmente fraude (evita bloqueios indevidos de clientes bons).
- **F1-Score:** equilíbrio harmônico entre Precisão e Recall.
- **Curva Precisão-Recall (PR-AUC):** mais informativa que a curva ROC em bases desbalanceadas, pois a ROC pode parecer alta mesmo com muitos falsos positivos.

---

## 2. Preparação dos Dados

1. **Exploração inicial:** carregamento direto da URL com `pandas.read_csv()` e medição da proporção das classes com `value_counts(normalize=True)`.
2. **Transformação de valor:** criação da coluna `Amount_log` com `np.log1p(Amount)` (e remoção de `Amount` original) para suavizar a assimetria dos valores altos.
3. **Divisão estratificada:** separação em treino e teste (80/20) com `train_test_split(..., stratify=y, random_state=42)`, mantendo a proporção de ~0,17% de fraudes em ambos os conjuntos.
4. **Padronização sem vazamento de dados:** aplicação do `StandardScaler` ajustado (`fit_transform`) apenas nos dados de treino e aplicado (`transform`) no teste.

---

## 3. Comparação entre Modelos (Classe 1 - Fraude)

Foram treinados e comparados três modelos com tratamento de desbalanceamento (`class_weight='balanced'` na Regressão Logística e Random Forest, e `scale_pos_weight` no XGBoost):

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1-Score (Fraude) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | *preencher* | *preencher* | *preencher* | *preencher* |
| **Random Forest** | *preencher* | *preencher* | *preencher* | *preencher* |
| **XGBoost** | *preencher* | *preencher* | *preencher* | *preencher* |

> *Observação: os gráficos da Curva ROC e da Curva Precisão-Recall estão salvos nas saídas do notebook `.ipynb` neste repositório.*

---

## 4. Pipeline, GridSearchCV e Limiar de Decisão

Para evitar vazamento de dados durante a validação cruzada, a padronização e o modelo foram encapsulados em um `Pipeline`. Em seguida, foi feita uma busca de hiperparâmetros com `GridSearchCV` priorizando a métrica `scoring='recall'`.

Na avaliação final, o limiar de decisão foi reduzido de **0,5 para 0,3**:
- **Limiar 0,5:** *preencher recall / precisão / F1 obtidos*
- **Limiar 0,3:** *preencher recall / precisão / F1 obtidos*

**Trade-off:** ao baixar o limiar para `0,3`, o modelo fica mais sensível às fraudes (aumenta o **Recall**), ao custo de gerar mais falsos positivos (queda na **Precisão**). Em cenários reais de cartão de crédito, esse ajuste costuma ser viável quando o custo de deixar passar uma fraude supera o custo de uma verificação extra com o cliente.

---

## 5. Explicabilidade com SHAP

Para entender o que mais influenciou as previsões de fraude no modelo **XGBoost**, foi utilizado o `shap.TreeExplainer` sobre uma amostra do conjunto de teste (`summary_plot`).

- **Principais variáveis que pesaram na decisão:** *ex.: `V14`, `V17`, `V12`, `V10`, etc. — substitua pelas top variáveis do seu gráfico SHAP.*
- O gráfico mostra não apenas a importância global de cada feature, mas também como valores altos ou baixos empurram a transação para a classificação de fraude ou normal.

---

## 6. O que foi ajustado em relação ao guia original

- Organização do fluxo em um único notebook reprodutível no Google Colab com leitura direta da URL oficial do dataset.
- Padronização dos modelos com tratamento explícito de desbalanceamento (`class_weight='balanced'` e `scale_pos_weight`).
- Comparação direta dos limiares `0.5` e `0.3` dentro do mesmo `Pipeline` otimizado pelo `GridSearchCV`.

---

## Como Executar

1. Abra o notebook pelo link do Google Colab no topo deste README (ou faça upload do arquivo `.ipynb` presente neste repositório).
2. Execute as células em ordem (**Ambiente de execução → Executar tudo**).
3. O dataset será carregado automaticamente pela URL, sem necessidade de download manual.
