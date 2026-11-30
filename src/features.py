from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO_DADOS = RAIZ / "data" / "voos_amostra.csv.gz"
ARQUIVO_MODELO = RAIZ / "models" / "modelo_voos.joblib"

CATEGORICAS = ["airline_code", "origin", "dest", "rota"]
NUMERICAS = ["month", "day_of_week", "hora_partida", "hora_chegada",
             "sched_elapsed_time", "distance"]
FEATURES = CATEGORICAS + NUMERICAS


def carregar_dados(caminho=ARQUIVO_DADOS) -> pd.DataFrame:
    return pd.read_csv(caminho, parse_dates=["flight_date"])


def criar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria as variáveis derivadas. Não usa nada que só se sabe depois do voo."""
    df = df.copy()
    df["rota"] = df["origin"] + "-" + df["dest"]
    for origem, destino in [("sched_dep_time", "hora_partida"),
                            ("sched_arr_time", "hora_chegada")]:
        df[destino] = (df[origem] // 100) % 24 + (df[origem] % 100) / 60
    return df
