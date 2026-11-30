def adicionar_blocos(X):
    X = X.copy()
    X["bloco_partida"] = X["hora_partida"].astype(int)
    X["bloco_chegada"] = X["hora_chegada"].astype(int)
    return X
