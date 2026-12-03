import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

print("Christian Garcia Jimenez Nc = 0068")
# ==========================================
# DATOS DEL ALUMNO PARA TÍTULOS
# ==========================================
autor = "Christian Garcia Jimenez Nc = 0068"

# ==========================================
# PASO 2: DATASET DE ACTIVIDAD DE ARCHIVOS (RANSOMWARE)
# ==========================================
os.makedirs("datos", exist_ok=True)

# Ejercicio No 23: Detección de Ransomware por actividad de archivos
datos_ransomware = {
    "Proceso_ID": [f"PID-{i:03d}" for i in range(1, 13)],
    "Archivos_Modificados_Min": [3, 5, 420, 500, 2, 4, 6, 3, 450, 520, 390, 480],
    "Entropia_Escritura": [3.2, 3.5, 7.9, 8.0, 3.1, 3.4, 3.6, 3.3, 7.8, 8.0, 7.7, 7.9],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]  # 0=Proceso Sano, 1=Ransomware, -1=Sin etiquetar
}

# Etiquetas reales correspondientes a los 12 procesos (para evaluar la precisión al final)
etiquetas_reales = np.array([0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])

df = pd.DataFrame(datos_ransomware)
df.to_csv("datos/actividad_ransomware.csv", index=False)

print(f"\n--- RESUMEN DE ETIQUETAS INICIALES ({autor}) ---")
print(df["Etiqueta"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    0: "Proceso Sano (0)",
    1: "Ransomware (1)"
}))

# ==========================================
# PASO 3: ESCALADO DE CARACTERÍSTICAS
# ==========================================
X = df[["Archivos_Modificados_Min", "Entropia_Escritura"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# ==========================================
# PASO 4: CONFIGURACIÓN Y ENTRENAMIENTO SEMISUPERVISADO
# ==========================================
# RETO 2 - EXPLICACIÓN SOBRE EL UMBRAL (threshold):
# - Con threshold=0.99 (muy estricto): El modelo exige casi 100% de certeza. Se realizan
#   más iteraciones o algunos procesos dudosos quedan sin auto-etiquetarse porque no
#   alcanzan ese nivel de seguridad, priorizando evitar falsos positivos.
# - Con threshold=0.60 (muy permisivo): El modelo auto-etiqueta casi todo en 1 sola iteración
#   con baja confianza, aumentando el riesgo de propagar errores si se equivoca al inicio.
# - Con threshold=0.85: Mantiene un equilibrio óptimo entre cobertura y seguridad.

modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# Entrenamos combinando los 4 procesos etiquetados y los 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Proceso Sano", 1: "RANSOMWARE DETECTADO"})

print(f"\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ({autor}) ---")
print(df["Estado_Final"].value_counts())

print("\nProcesos de ransomware descubiertos automáticamente:")
print(df[(df["Etiqueta"] == -1) & (df["Prediccion_Final"] == 1)])

# ==========================================
# RETO 1: EVALUACIÓN DE PRECISIÓN REAL (ACCURACY)
# ==========================================
precision = accuracy_score(etiquetas_reales, df["Prediccion_Final"])
print(f"\n--- EVALUACIÓN DEL MODELO ({autor}) ---")
print(f"Precisión real alcanzada (con solo 4 procesos etiquetados): {precision * 100:.2f}%")

# ==========================================
# PASO 5: VISUALIZACIÓN DE RESULTADOS (ANTES VS. DESPUÉS)
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"Detección de Ransomware por Actividad de Archivos - {autor}", fontsize=13, fontweight="bold")

# Gráfica 1: Lo que se conocía al principio
sns.scatterplot(
    data=df, x="Archivos_Modificados_Min", y="Entropia_Escritura",
    hue="Etiqueta", palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=110, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (66.7% Sin Etiquetar en Gris)")
axes[0].set_xlabel("Archivos Modificados por Minuto")
axes[0].set_ylabel("Entropía de Escritura (0 - 8 bits)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df, x="Archivos_Modificados_Min", y="Entropia_Escritura",
    hue="Estado_Final", palette={"Proceso Sano": "dodgerblue", "RANSOMWARE DETECTADO": "crimson"},
    s=110, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas)")
axes[1].set_xlabel("Archivos Modificados por Minuto")
axes[1].set_ylabel("Entropía de Escritura (0 - 8 bits)")

plt.tight_layout()
plt.show()

# ==========================================
# RETO 3: EVALUADOR DE PROCESOS EN TIEMPO REAL
# ==========================================
print(f"\n--- EVALUADOR DE PROCESOS EN TIEMPO REAL ({autor}) ---")
try:
    archivos_usuario = float(input("Ingresa la cantidad de archivos modificados/min (ej. 460): "))
    entropia_usuario = float(input("Ingresa la entropía de escritura (0.0 a 8.0, ej. 7.8): "))

    # Convertir a DataFrame con los mismos nombres de columnas y escalar
    nuevo_proceso = pd.DataFrame(
        [[archivos_usuario, entropia_usuario]],
        columns=["Archivos_Modificados_Min", "Entropia_Escritura"]
    )
    nuevo_proceso_escalado = scaler.transform(nuevo_proceso)

    prediccion = modelo_semisupervisado.predict(nuevo_proceso_escalado)[0]
    probabilidades = modelo_semisupervisado.predict_proba(nuevo_proceso_escalado)[0]

    print(f"\nAnalizando proceso ({archivos_usuario} archivos/min, entropía {entropia_usuario})...")
    if prediccion == 1:
        print(f"🚨 ALERTA DE RANSOMWARE (Confianza: {probabilidades[1]*100:.1f}%) -> PROCESO TERMINADO Y AISLADO.")
    else:
        print(f"✅ PROCESO SANO (Confianza: {probabilidades[0]*100:.1f}%) -> EJECUCIÓN PERMITIDA.")
except ValueError:
    print("Error: Debes ingresar valores numéricos válidos.")

print("\nChristian Garcia Jimenez Nc = 0068")