# ============================================================
# BLOQUE 4. APRENDIZAJE NO SUPERVISADO: K-MEANS (ACTIVIDAD 3)
#
# "No supervisado" = aqui NO se le da la respuesta.
# K-Means solo junta los envios que se parecen entre si
# y forma grupos (clusters). Aqui se le piden 3 grupos.
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import joblib

# Aqui ya uso la lista de variables de config.py y el interruptor para cargar el modelo.
# Cuando agregue las variables nuevas le hice su propia lista a K-Means, sin las de si o no.
from config import VARIABLES_KMEANS, REENTRENAR

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


def segmentar_envios(datos):

    print("\n" + "=" * 65)
    print("ACTIVIDAD 3: K-MEANS")
    print("=" * 65)

    # Las variables con las que va a agrupar vienen de config.py.
    # La columna retraso no va aqui porque es no supervisado.

    X_kmeans = datos[VARIABLES_KMEANS]

    # Tambien le puse que cargue el modelo y el escalador si ya existen, para no reentrenar.
    ruta_kmeans = "modelos/kmeans.joblib"
    ruta_escalador = "modelos/escalador.joblib"

    # Si ya estan guardados, se cargan y se ahorra el entrenamiento.

    if os.path.exists(ruta_kmeans) and os.path.exists(ruta_escalador) and not REENTRENAR:

        print("\nCARGANDO MODELO GUARDADO...")

        escalador = joblib.load(ruta_escalador)
        modelo_kmeans = joblib.load(ruta_kmeans)

        # Se estandariza con el escalador guardado y se pide el grupo.
        X_escalado = escalador.transform(X_kmeans)
        datos["cluster"] = modelo_kmeans.predict(X_escalado)

    else:

        # Se estandariza para que todas las variables queden en la misma escala.
        # K-Means mide distancias y sin esto la distancia en km, que llega a 1500,
        # pesaria mucho mas que el trafico que va de 1 a 10.

        escalador = StandardScaler()

        X_escalado = escalador.fit_transform(X_kmeans)

        # Se arma el modelo.

        modelo_kmeans = KMeans(
            n_clusters=3,       # se quieren 3 grupos
            random_state=42,    # para que salga siempre igual
            n_init=10           # lo intenta 10 veces y se queda con el mejor
        )

        # Se entrena y a cada envio se le asigna su numero de grupo, 0, 1 o 2,
        # en una columna nueva llamada cluster.

        datos["cluster"] = modelo_kmeans.fit_predict(
            X_escalado
        )

        # Se guardan el modelo y el escalador para la proxima vez.
        # El escalador tambien, porque a un envio nuevo hay que
        # estandarizarlo de la misma forma antes de pedirle su grupo.

        joblib.dump(modelo_kmeans, ruta_kmeans)
        joblib.dump(escalador, ruta_escalador)

    # Cuantos envios cayeron en cada grupo.

    print("\nCANTIDAD POR CLUSTER:")

    conteo = datos["cluster"].value_counts().sort_index()

    print(conteo)

    # El perfil de cada grupo es el promedio de cada variable por cluster.
    # Con esto se explica como es cada grupo.

    perfil = datos.groupby("cluster")[
        VARIABLES_KMEANS + ["retraso"]
    ].mean()

    # El promedio de retraso por 100 da el porcentaje de retrasos del grupo.
    perfil["porcentaje_retrasos"] = (
        datos.groupby("cluster")["retraso"].mean() * 100
    )

    print("\nPERFILES DE CLUSTERS:")
    print(perfil)

    perfil.to_csv(
        "resultados/perfil_clusters.csv"
    )

    # Grafica de dispersion.
    # Un millon de puntos seria muy pesado, asi que se toman 15,000 al azar.

    muestra = datos.sample(
        15000,
        random_state=42
    )

    # Esta grafica la cambie porque con distancia contra peso no se entendia nada,
    # los colores salian revueltos. Revisando los perfiles vi que K-Means separo
    # por trafico y paquetes, asi que grafique esas y le agregue las barras de retrasos.
    # Cuando agregue las variables nuevas los grupos cambiaron y ahora separa por clima y peso,
    # asi que cambie los ejes otra vez a esas dos.

    # Un color por grupo, con tonos de la paleta un poco mas fuertes para que se vean.
    colores = ["#5F7DB8", "#D98BAE", "#4FAF8F"]

    # El clima es entero, asi que muchos puntos caen en la misma linea.
    # Se le suma un pequeño valor al azar, llamado jitter, solo para dibujarlos separados.
    # El peso ya trae decimales y no lo necesita.
    rng = np.random.default_rng(42)
    x = muestra["clima"] + rng.uniform(-0.35, 0.35, len(muestra))
    y = muestra["peso_kg"]

    # Centro de cada grupo, regresado a valores normales sin estandarizar.
    centros = escalador.inverse_transform(modelo_kmeans.cluster_centers_)
    i_clima = VARIABLES_KMEANS.index("clima")
    i_peso = VARIABLES_KMEANS.index("peso_kg")

    fig, (izq, der) = plt.subplots(
        1, 2,
        figsize=(13, 5.5),
        gridspec_kw={"width_ratios": [2, 1]}   # la de puntos mas ancha
    )

    # A la izquierda van los puntos de cada grupo
    for grupo in sorted(muestra["cluster"].unique()):

        filtro = muestra["cluster"] == grupo
        retraso_grupo = perfil.loc[grupo, "porcentaje_retrasos"]

        izq.scatter(
            x[filtro],
            y[filtro],
            s=6,
            alpha=0.35,
            color=colores[grupo],
            label=f"Grupo {grupo} ({retraso_grupo:.0f}% retrasos)"
        )

        # El centro del grupo se marca con una X grande.
        izq.scatter(
            centros[grupo, i_clima],
            centros[grupo, i_peso],
            s=250,
            marker="X",
            color=colores[grupo],
            edgecolor="black",
            linewidth=1.2
        )

    izq.set_xlabel("Clima (1 soleado a 5 tormenta)")
    izq.set_ylabel("Peso del envio en kg")
    izq.set_title("Grupos de envios (X = centro del grupo)")
    izq.set_xticks(range(1, 6))
    # La leyenda va abajo de la grafica para que no tape los puntos.
    izq.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, markerscale=3, frameon=False)
    izq.grid(alpha=0.25)

    # A la derecha que tanto se retrasa cada grupo
    grupos = perfil.index
    barras = der.bar(
        [f"Grupo {g}" for g in grupos],
        perfil["porcentaje_retrasos"],
        color=[colores[g] for g in grupos]
    )

    # Se escribe el porcentaje encima de cada barra.
    der.bar_label(barras, fmt="%.1f%%", padding=3)

    der.set_ylim(0, 105)
    der.set_ylabel("% de envios con retraso")
    der.set_title("Retrasos por grupo")
    der.grid(axis="y", alpha=0.25)

    fig.suptitle("Segmentacion de envios con K-Means", fontsize=14)

    plt.tight_layout()

    plt.savefig(
        "resultados/segmentacion_kmeans.png",
        dpi=110
    )

    plt.close()

    # Se guarda la tabla completa ya con su columna de cluster.

    datos.to_csv(
        "resultados/envios_segmentados.csv",
        index=False
    )

    # Le agregue return para poder mostrar esto en la pagina.
    # Se regresan los resultados para Flask.
    return {
        "conteo": conteo,
        "perfil": perfil
    }
