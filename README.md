# Qual a chance de um voo ser cancelado ou atrasar?

Projeto de Aprendizagem de Máquina com voos domésticos dos EUA.

**Integrantes:** Bruno Miranda Tessilla, Endric Mateus Frühauf, Nicolas Stringari, Paulo Henrique Vidal

## Objetivo
Estimar, **no momento da compra da passagem**, duas probabilidades para um voo:

1. de ser **cancelado**;
2. de **chegar 15 minutos ou mais atrasado**, caso opere.

**Quem pode usar:** passageiros (comparar horários e companhias), agências de viagem (sugerir conexões com mais folga) e equipes de planejamento de companhias e aeroportos (identificar rotas e horários de risco).

## Dados
- Fonte: [US Flight Delays & Cancellations 2025-2026](https://www.kaggle.com/datasets/samuelpombourcq/us-flight-delays-and-cancellations-2025-2026) (Kaggle, Samuel Pombourcq), com dados do Bureau of Transportation Statistics (BTS).
- Usamos uma **amostra de 500.000 voos** (01/01/2025 a 31/08/2026; 14 companhias), obtida da [cópia pública no GitHub](https://github.com/kamlesh1285/Airline-Delay-and-Cancellation-Analysis) (`data/raw/flights_sample.csv`). A participação das companhias na amostra é praticamente igual à do resumo da base completa (cerca de 11,7 milhões de voos).
- `data/voos_amostra.csv.gz` contém a amostra apenas com as 18 colunas relevantes.

## Como executar
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Preparação, treino e avaliação (cerca de 2 min; recria o modelo)
cd notebooks
jupyter nbconvert --to notebook --execute --inplace modelo_voos.ipynb
cd ..

# 2. Demonstração no terminal
python predict.py --cia AA --origem ORD --destino LGA --data 2026-12-18 --hora 17:30

# 3. Demonstração com interface web
streamlit run app.py
```

Exemplo de saída:
```
American Airlines | ORD -> LGA | 2026-12-18 às 17:30

Cancelamento: 3.7%  (média geral 1.7%: acima da média)
Atraso de 15 min ou mais (se o voo operar): 44.4%  (média geral 22.1%: acima da média)
Chance de cancelar OU atrasar: 46.5%  (cerca de 46 em cada 100 voos como este)
Estimativa histórica, sem previsão do tempo nem informações do dia do voo.
```

## Preparação e modelagem
| Decisão | Justificativa |
|---|---|
| Dois modelos binários | Cancelamento (todos os voos) e atraso (só voos operados e não desviados) são fenômenos diferentes |
| Não imputar atrasos nulos | Voo cancelado ou desviado não tem atraso de chegada comparável |
| Remover variáveis pós-voo (atraso na partida, táxi, causas) | Evitar vazamento de dados |
| Variáveis: companhia, origem, destino, rota, mês, dia da semana, horários, duração, distância | Conhecidas na compra |
| Target Encoding para aeroportos e rotas | Alta cardinalidade; calculado só com dados de treino |
| Sem SMOTE ou pesos de classe | Queremos probabilidades; rebalancear as distorce |
| Comparação: taxa média, regressão logística, gradient boosting | Da referência mais simples ao modelo com interações |

**Principais achados da exploração:** o atraso sobe ao longo do dia (cerca de 9% às 5h e 33% às 20h); há picos de atraso no verão e em dezembro; o clima responde por 64% dos cancelamentos; os 5% piores dias concentram 34% dos cancelamentos.

## Avaliação
Divisão **temporal**: treino (jan/2025 a fev/2026), validação (mar a mai/2026) e teste (jun a ago/2026). Modelo e hiperparâmetros foram escolhidos pelo menor log loss na validação; o modelo final foi re-treinado com treino + validação.

### Resultados no teste
| Tarefa | Modelo | ROC AUC | PR AUC | Brier | Log loss |
|---|---|---|---|---|---|
| Cancelamento (2,13%) | Referência | 0,500 | 0,021 | 0,0209 | 0,1037 |
| | Logística | 0,732 | 0,059 | 0,0206 | **0,0968** |
| | **Boosting (escolhido)** | **0,741** | **0,072** | 0,0206 | 0,0979 |
| Atraso (26,9%) | Referência | 0,500 | 0,269 | 0,1988 | 0,5883 |
| | Logística | 0,683 | 0,411 | 0,1815 | 0,5424 |
| | **Boosting (escolhido)** | **0,691** | **0,427** | **0,1796** | **0,5372** |

- Nos **10% de maior risco de atraso**, 50% dos voos atrasaram (geral: 27%).
- Os **10% de maior risco de cancelamento** concentraram 33% dos cancelamentos (3,3 vezes a média).

![Calibração](reports/03_calibracao.png)

## Erros e limitações
- A capacidade de previsão é **moderada**. O modelo compara riscos, mas não diz com certeza o que vai acontecer.
- **Cancelamento é subestimado** no teste (média prevista de 1,34% contra 2,13% real), principalmente nas faixas de maior risco e em companhias como a B6 (1,6% previsto contra 6,6% real). O ganho de Brier sobre a referência é muito pequeno.
- Picos diários (até 12% de cancelamento no teste) não são previstos: falta informação de **clima e do dia da operação**.
- No limiar que maximiza o F1 na validação: cancelamento com precisão de 10% e recall de 20%; atraso com precisão de 36% e recall de 78%, mas alertando 58% dos voos. Por isso a demonstração mostra probabilidades.
- No cancelamento, logística e boosting são praticamente equivalentes.
- Menos de dois anos de histórico, apenas uma amostra e apenas voos domésticos dos EUA. Rotas raras são menos confiáveis.
- A demonstração usa o modelo treinado até maio/2026 e assume a duração típica da rota.

**Próximos passos:** integrar dados meteorológicos, treinar com a base completa, validar em várias janelas de tempo.

## Estrutura
```
├── data/voos_amostra.csv.gz      dados
├── notebooks/modelo_voos.ipynb   exploração, treino e avaliação
├── src/                          preparação compartilhada
├── models/modelo_voos.joblib     modelo treinado
├── reports/                      gráficos e métricas
├── predict.py                    demonstração (terminal)
└── app.py                        demonstração (web)
```
