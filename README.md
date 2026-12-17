# Detecção de Anomalias em Transações em Python

Projeto de detecção de fraudes em transações de cartão de crédito desenvolvido no **Google Colab** como parte do laboratório da **DIO** (*Detecção de Anomalias em Transações em Python*), com foco em tratamento de desbalanceamento severo, métricas adequadas à classe minoritária, ajuste de limiar/hiperparâmetros e explicabilidade com **SHAP**.

---

## 1. O Problema e o Desbalanceamento

A base utilizada (`creditcard.csv`) contém **284.807 transações** e **31 colunas**, sendo:
- `Time`: tempo decorrido em segundos desde a primeira transação da base.
- `V1` a `V28`: variáveis numéricas transformadas via **PCA** por questões de privacidade.
- `Amount`: valor monetário da transação.
- `Class`: variável alvo (`0` = transação normal/legítima, `1` = fraude).

Apenas **492 transações (~0,17%)** são fraudes, contra **284.315 (~99,83%)** transações normais. Em um cenário tão desbalanceado, **a acurácia engana**: um modelo ingênuo que classificasse todas as transações como legítimas (`0`) atingiria **~99,83% de acurácia**, mas deixaria passar **100% das fraudes**.

Por isso, a avaliação priorizou as métricas da classe `1` (fraude):
- **Recall (Sensibilidade):** proporção de fraudes reais corretamente identificadas pelo modelo (reduz perdas financeiras).
- **Precisão:** proporção de alertas de fraude que realmente correspondem a fraudes (reduz bloqueios/atritos indevidos em clientes).
- **F1-score:** média harmônica entre Precisão e Recall, útil para equilibrar captura de fraudes e alarmes falsos.
- **Curvas ROC e Precision-Recall (PR):** a curva **Precision-Recall** (e seu `PR-AUC`) é especialmente informativa em bases desbalanceadas por focar no desempenho sobre a classe minoritária.

---

## 2. Preparação dos Dados

- **Leitura direta via URL:** os dados são carregados diretamente da URL oficial via `pandas.read_csv(...)`, mantendo o notebook reproduzível sem versionar o arquivo `.csv` (que ultrapassa 100 MB) no GitHub.
- **Transformação logarítmica em `Amount`:** aplicada a função `np.log1p` para reduzir a assimetria de valores extremos e lidar com segurança com valores iguais a zero, gerando `Amount_log`.
- **Divisão estratificada (`80/20`):** `train_test_split` com `stratify=y` e `random_state=42`, preservando a proporção de fraudes no treino (`0,1729%`) e no teste (`0,1720%`, com `56.962` transações e `98` fraudes reais).
- **Padronização e `Pipeline`:** uso de `StandardScaler` em `Time` e `Amount_log` (mantendo `V1`–`V28` sem alteração) encapsulado em `ColumnTransformer` + `Pipeline` para evitar *data leakage*.

---

## 3. Comparação dos Modelos (Conjunto de Teste)

Avaliação inicial no conjunto de teste (`56.962` transações, sendo `98` fraudes):

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-score (Fraude) | ROC-AUC | PR-AUC | TP / FN / FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | `0.7857` | `0.8370` | `0.8105` | `0.9732` | `0.8371` | `77` / `21` / `15` |
| **XGBoost** | `0.8469` | `0.6434` | `0.7313` | `0.9737` | `0.8522` | `83` / `15` / `46` |
| **Regressão Logística** | `0.9184` | `0.0602` | `0.1129` | `0.9712` | `0.7113` | `90` / `8` / `1406` |

- **Random Forest** apresentou o maior **F1-score (`0.8105`)** e **Precisão (`0.8370`)** com apenas `15` falsos positivos no limiar padrão.
- **XGBoost** obteve o maior **PR-AUC (`0.8522`)** e **Recall (`0.8469`)** entre os modelos baseados em árvores na comparação inicial (`83` fraudes capturadas).
- **Regressão Logística** alcançou o maior **Recall (`0.9184`)**, porém com baixa precisão (`0.0602`) e `1.406` alarmes falsos.

---

## 4. Limiar de Decisão, Otimização e Explicabilidade (SHAP)

- **Teste de limiar (`0.5` vs. `0.3`) no Pipeline XGBoost inicial:**
  - **Limiar `0.5`:** Recall `0.8367` | Precisão `0.8723` | F1 `0.8542` (`TP: 82`, `FN: 16`, `FP: 12`).
  - **Limiar `0.3`:** Recall `0.8367` | Precisão `0.8632` | F1 `0.8497` (`TP: 82`, `FN: 16`, `FP: 13`).
- **`GridSearchCV` focado em `recall` (`cv=3`):**
  - Melhores hiperparâmetros encontrados: `{'clf__learning_rate': 0.05, 'clf__max_depth': 4}` (`Recall CV: 0.8477`).
  - Aplicando o limiar **`0.3`** no melhor estimador sobre o teste, o **Recall subiu para `0.9082`**, mas a **Precisão caiu para `0.1107`** (`F1: 0.1973`) — evidenciando o trade-off prático entre maximizar a detecção de fraudes e controlar o volume de alertas falsos.
- **Explicabilidade com SHAP:**
  - Utilização de `shap.TreeExplainer` sobre o modelo XGBoost treinado para analisar tanto a importância global das variáveis (`beeswarm`) quanto a contribuição individual em transações específicas (`waterfall`), permitindo auditar quais sinais levaram a uma classificação de risco.

---

## 5. Adaptações Feitas em Relação à Aula

- **Agilidade computacional no Colab:** utilização de `tree_method="hist"` no **XGBoost** e configuração de `n_estimators=50` e `max_depth=12` no **Random Forest** durante a comparação inicial para viabilizar execuções mais rápidas na CPU do ambiente gratuito.
- **Análise explícita do trade-off de limiar:** avaliação comparativa do impacto de reduzir o limiar para `0.3` antes e após o `GridSearchCV`, destacando não apenas o ganho de recall, mas também a queda de precisão.

---

## 6. Como Executar

1. Abra o notebook (`.ipynb`) no **Google Colab** (ou ambiente Python com `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn` e `shap`).
2. Execute as células em sequência — o dataset é baixado automaticamente da URL durante a execução.
