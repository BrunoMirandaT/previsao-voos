"""Interface web da demonstração:  streamlit run app.py"""
from datetime import date, time

import pandas as pd
import streamlit as st

from predict import carregar_modelo, nivel, prever

st.set_page_config(page_title="Risco do voo")
pacote = st.cache_resource(carregar_modelo)()
rotas = pacote["rotas"]

st.title("Seu voo vai atrasar ou ser cancelado?")
st.caption("Voos domésticos dos EUA. Estimativa baseada no histórico de jan/2025 a mai/2026.")

col1, col2 = st.columns(2)
origem = col1.selectbox("Origem", sorted(rotas.origin.unique()),
                        index=sorted(rotas.origin.unique()).index("ORD"))
destinos = sorted(rotas[rotas.origin == origem].dest.unique())
destino = col2.selectbox("Destino", destinos,
                         index=destinos.index("LGA") if "LGA" in destinos else 0)
cias = sorted(rotas[(rotas.origin == origem) & (rotas.dest == destino)].airline_code)
cia = st.selectbox("Companhia", cias, format_func=lambda c: f"{c} - {pacote['companhias'][c]}")
col3, col4 = st.columns(2)
dia = col3.date_input("Data", date(2026, 12, 18))
hora = col4.time_input("Partida programada", time(17, 30))

r = prever(pacote, cia, origem, destino, dia.isoformat(), hora.strftime("%H:%M"))

st.subheader("Resultado")
m1, m2, m3 = st.columns(3)
for coluna, chave, rotulo in [(m1, "cancelamento", "Cancelamento"), (m2, "atraso", "Atraso 15+ min")]:
    media = pacote["medias"][chave]
    coluna.metric(rotulo, f"{r[chave]:.1%}")
    coluna.caption(f"Média: {media:.1%} ({nivel(r[chave], media)})")
m3.metric("Algum dos dois", f"{r['algum_problema']:.1%}")
if r["voos_no_historico"] < 30:
    st.warning(f"Só {r['voos_no_historico']} voos desta companhia na rota na amostra: estimativa menos confiável.")

st.subheader("E se o horário fosse outro?")
horarios = [f"{h:02d}:00" for h in range(6, 23, 2)]
comparacao = pd.DataFrame(
    [prever(pacote, cia, origem, destino, dia.isoformat(), h) for h in horarios], index=horarios)
st.bar_chart(comparacao[["atraso"]].mul(100).rename(columns={"atraso": "Chance de atraso (%)"}))
st.caption("Simulação do modelo: nem todos esses horários existem na malha da companhia. "
           "O modelo não considera clima nem acontecimentos do dia.")
