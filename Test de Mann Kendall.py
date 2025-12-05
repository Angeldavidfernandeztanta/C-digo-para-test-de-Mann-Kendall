import pandas as pd
import numpy as np
from scipy.stats import norm

# Rutas genéricas (el archivo debe estar en la misma carpeta del script)
ruta_csv = "datos_entrada.csv"
ruta_salida = "resultado_mann_kendall.csv"

# Lectura del archivo
df = pd.read_csv(ruta_csv, sep=';', encoding='utf-8')
df.columns = [c.strip().lower() for c in df.columns]

col_x = 'x'
col_y = 'y'

# Identificación de columnas mensuales
cols_meses = [c for c in df.columns if '-' in c and len(c.split('-')[1]) == 2]

# Ordenamiento cronológico
meses_orden = ['ene', 'feb', 'mar', 'abr', 'may', 'jun',
               'jul', 'ago', 'set', 'oct', 'nov', 'dic']

def ordenar_col(c):
    mes, año = c.split('-')
    año = int(año)
    año_full = 1900 + año if año >= 50 else 2000 + año
    return año_full * 12 + meses_orden.index(mes)

cols_meses = sorted(cols_meses, key=ordenar_col)

# Implementación del test de Mann-Kendall
def mann_kendall_test(serie):
    serie = np.array(serie, dtype=float)
    serie = serie[~np.isnan(serie)]
    n = len(serie)

    if n < 8:
        return np.nan, np.nan, 'Insuficiente'

    S = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            if serie[j] > serie[i]:
                S += 1
            elif serie[j] < serie[i]:
                S -= 1

    varS = (n * (n - 1) * (2 * n + 5)) / 18

    if S > 0:
        Z = (S - 1) / np.sqrt(varS)
    elif S < 0:
        Z = (S + 1) / np.sqrt(varS)
    else:
        Z = 0

    Tau = S / (0.5 * n * (n - 1))
    p = 2 * (1 - norm.cdf(abs(Z)))
    p_signed = p if Tau >= 0 else -p

    if p <= 0.01:
        sig = 'Creciente (1%)' if Tau > 0 else 'Decreciente (1%)'
    elif p <= 0.05:
        sig = 'Creciente (5%)' if Tau > 0 else 'Decreciente (5%)'
    else:
        sig = 'No significativo'

    return Tau, p_signed, sig

# Procesamiento general
resultados = []
for i, fila in df.iterrows():
    serie = fila[cols_meses].astype(float).values
    serie = serie[~np.isnan(serie)]

    n_anios = len(serie) // 12
    if n_anios == 0:
        continue

    serie = serie[:n_anios * 12]
    serie_anual = np.nanmean(serie.reshape(n_anios, 12), axis=1)

    Tau, p_signed, sig = mann_kendall_test(serie_anual)

    resultados.append({
        'N': fila.get('n', i + 1),
        'X': fila[col_x],
        'Y': fila[col_y],
        'Tau': Tau,
        'P_value': p_signed,
        'Significancia': sig
    })

df_res = pd.DataFrame(resultados)
df_res.to_csv(ruta_salida, sep=';', index=False, encoding='utf-8-sig')

print("Proceso completado.")
print(f"Archivo exportado: {ruta_salida}")
print(df_res['Significancia'].value_counts())
