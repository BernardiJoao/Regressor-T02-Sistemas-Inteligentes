# Regressão da Probabilidade de Sobrevivência de Vítimas (T02)

Comparação entre **árvores de decisão (CART)** e **redes neurais (MLP)** para estimar a probabilidade de sobrevivência (`sobr`, de 0 a 1) de vítimas de acidentes, a partir de sinais vitais e lesões. Projeto desenvolvido para a disciplina de Sistemas Inteligentes (UTFPR).

> ⚠️ Os dados são sintéticos. Este projeto tem fins acadêmicos e **não deve ser usado em decisões clínicas**.

## Dados

Cada vítima é descrita por 10 atributos:

| Atributo | Descrição                    |
|----------|------------------------------|
| `idade`  | Idade (anos)                 |
| `fc`     | Frequência cardíaca          |
| `fr`     | Frequência respiratória      |
| `pas`    | Pressão arterial sistólica   |
| `spo2`   | Saturação de oxigênio (%)    |
| `temp`   | Temperatura corporal (°C)    |
| `pr`     | Pulso radial (0 ou 1)        |
| `sg`     | Nível de sangramento (0 a 3) |
| `fx`     | Fratura (0 ou 1)             |
| `queim`  | Nível de queimadura (0 a 3)  |

## Metodologia

1. Geração de 10.000 vítimas para treino e validação (ruído de 3%, semente 42).
2. Validação cruzada com 10 *folds*, usando o erro quadrático médio (MSE).
3. Três configurações de cada algoritmo: **U**, **E** e **O**, em ordem crescente de complexidade.
4. Retreino das configurações **E** com todos os dados.
5. Teste cego com 1.300 vítimas novas (semente 999).

## Configurações testadas

| CART               | U   | E  | O    |
|--------------------|-----|----|------|
| `max_depth`        | 2   | 8  | None |
| `min_samples_leaf` | 100 | 15 | 1    |

| MLP                 | U      | E        | O             |
|---------------------|--------|----------|---------------|
| Camadas ocultas     | (3,)   | (32, 16) | (128, 64, 32) |
| Ativação            | tanh   | relu     | relu          |
| *Solver*            | sgd    | adam     | adam          |
| Taxa de aprendizado | 0,001  | 0,005    | 0,01          |
| Iterações máximas   | 100    | 400      | 600           |
| Regularização L2    | 0,0001 | 0,0001   | 0             |

Nas redes neurais, os atributos são padronizados com `StandardScaler`.

## Resultados

### Validação cruzada (MSE, menor é melhor)

| Modelo | Treino  | Validação |
|--------|---------|-----------|
| CART U | 0,00674 | 0,00674   |
| CART E | 0,00207 | 0,00242   |
| CART O | 0,00000 | 0,00371   |
| MLP U  | 0,00820 | 0,00823   |
| MLP E  | 0,00224 | 0,00245   |
| MLP O  | 0,00178 | 0,00203   |

A CART O apresentou sobreajuste claro. Já a MLP O obteve o menor erro de validação entre todas as configurações. A comparação final foi feita entre as configurações intermediárias (E).

### Teste cego (1.300 vítimas)

| Métrica | CART (E) | MLP (E)     |
|---------|----------|-------------|
| MSE     | 0,00237  | **0,00217** |
| RMSE    | 0,04864  | **0,04655** |

No teste cego, a MLP (E) teve MSE 8,44% menor que o da CART (E).

O relatório completo, com desvios e gráficos de dispersão, está em [`Tabela de Regressão.pdf`](Tabela%20de%20Regress%C3%A3o.pdf).

## Estrutura

```
.
├── regressão (2).py          # Treinamento, avaliação, teste cego e gráficos
├── gerar_dados_vitimas.py    # Gerador de dados sintéticos (Prof. Tacla)
├── melhor_cart.joblib        # CART (E) treinada
├── melhor_rn.joblib          # MLP (E) treinada (inclui a padronização)
├── scaler.joblib             # StandardScaler usado pela MLP
├── requirements.txt          # Dependências
└── Tabela de Regressão.pdf   # Relatório de resultados
```

## Como executar

É necessário ter o Python 3 instalado.

```bash
git clone https://github.com/SEU_USUARIO/NOME_DO_REPOSITORIO.git
cd NOME_DO_REPOSITORIO
pip install -r requirements.txt
python "regressão (2).py"
```

O script exibe as tabelas no terminal, salva os modelos e gera o arquivo `graficos_dispersao.png`. Feche as janelas dos gráficos para a execução continuar.

## Usando um modelo treinado

```python
import joblib
import pandas as pd

modelo = joblib.load("melhor_rn.joblib")

vitima = pd.DataFrame([{
    "idade": 35, "fc": 130, "fr": 30, "pas": 80, "spo2": 80,
    "temp": 39.0, "pr": 1, "sg": 2, "fx": 1, "queim": 1,
}])

print(modelo.predict(vitima))  # probabilidade de sobrevivência, cerca de 0,59
```

O `melhor_rn.joblib` já padroniza os dados. **Não aplique o `scaler.joblib` antes**, pois os valores seriam padronizados duas vezes.

## Autor

- João Vitor Bernardi

## Créditos

O gerador de dados sintéticos foi fornecido pelo Prof. Tacla.
