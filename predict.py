import argparse
import sys
from datetime import datetime

import joblib
import pandas as pd

from src.features import ARQUIVO_MODELO, FEATURES, criar_features


def carregar_modelo():
    if not ARQUIVO_MODELO.exists():
        raise FileNotFoundError("Modelo não encontrado.")
    return joblib.load(ARQUIVO_MODELO)


def nivel(prob, media):
    razao = prob / media
    if razao < 0.8:
        return "abaixo da média"
    if razao <= 1.25:
        return "próximo da média"
    return "acima da média"


def prever(pacote, cia, origem, destino, data, hora):
    """data: 'AAAA-MM-DD'; hora: 'HH:MM' (partida programada, horário local)."""
    cia, origem, destino = (s.strip().upper() for s in (cia, origem, destino))
    try:
        dia = datetime.strptime(data, "%Y-%m-%d")
        horario = datetime.strptime(hora, "%H:%M")
    except ValueError:
        raise ValueError("Use data no formato AAAA-MM-DD e hora no formato HH:MM.")

    rotas = pacote["rotas"]
    na_rota = rotas[(rotas.origin == origem) & (rotas.dest == destino)]
    if na_rota.empty:
        raise ValueError(f"A rota {origem}-{destino} não aparece no histórico.")
    voo = na_rota[na_rota.airline_code == cia]
    if voo.empty:
        opcoes = ", ".join(sorted(na_rota.airline_code))
        raise ValueError(f"{cia} não opera {origem}-{destino} no histórico. Opções: {opcoes}.")
    voo = voo.iloc[0]

    partida = horario.hour * 60 + horario.minute
    chegada = int(round(partida + voo.sched_elapsed_time + voo.fuso_min)) % 1440
    entrada = pd.DataFrame([{
        "airline_code": cia, "origin": origem, "dest": destino,
        "month": dia.month, "day_of_week": dia.isoweekday(),
        "sched_dep_time": horario.hour * 100 + horario.minute,
        "sched_arr_time": chegada // 60 * 100 + chegada % 60,
        "sched_elapsed_time": voo.sched_elapsed_time, "distance": voo.distance,
    }])
    X = criar_features(entrada)[FEATURES]
    p = {nome: float(m.predict_proba(X)[0, 1]) for nome, m in pacote["modelos"].items()}
    algum = p["cancelamento"] + (1 - p["cancelamento"]) * p["atraso"]
    return {**p, "algum_problema": algum, "voos_no_historico": int(voo.voos)}


def relatorio(pacote, r):
    linhas = []
    for chave, rotulo in [("cancelamento", "Cancelamento"),
                          ("atraso", "Atraso de 15 min ou mais (se o voo operar)")]:
        media = pacote["medias"][chave]
        linhas.append(f"{rotulo}: {r[chave]:.1%}  (média geral {media:.1%}: {nivel(r[chave], media)})")
    linhas.append(f"Chance de cancelar OU atrasar: {r['algum_problema']:.1%}  "
                  f"(cerca de {round(r['algum_problema'] * 100)} em cada 100 voos como este)")
    if r["voos_no_historico"] < 30:
        linhas.append(f"Atenção: só {r['voos_no_historico']} voos desta companhia na rota na amostra; "
                      "estimativa menos confiável.")
    linhas.append("Estimativa histórica, sem previsão do tempo nem informações do dia do voo.")
    return "\n".join(linhas)


def main():
    ap = argparse.ArgumentParser(description="Chance de um voo ser cancelado ou atrasar (EUA).")
    ap.add_argument("--cia", required=True, help="código da companhia, ex.: AA")
    ap.add_argument("--origem", required=True, help="aeroporto de origem, ex.: ORD")
    ap.add_argument("--destino", required=True, help="aeroporto de destino, ex.: LGA")
    ap.add_argument("--data", required=True, help="AAAA-MM-DD")
    ap.add_argument("--hora", required=True, help="partida programada HH:MM")
    a = ap.parse_args()
    try:
        pacote = carregar_modelo()
        r = prever(pacote, a.cia, a.origem, a.destino, a.data, a.hora)
    except (ValueError, FileNotFoundError) as erro:
        sys.exit(f"Erro: {erro}")
    print(f"\n{pacote['companhias'][a.cia.upper()]} | {a.origem.upper()} -> {a.destino.upper()} "
          f"| {a.data} às {a.hora}\n")
    print(relatorio(pacote, r))


if __name__ == "__main__":
    main()
