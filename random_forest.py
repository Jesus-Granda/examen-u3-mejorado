# ============================================================
# BLOQUE 3. APRENDIZAJE SUPERVISADO: RANDOM FOREST (ACTIVIDAD 2)
#
# "Supervisado" = se le dan los datos CON la respuesta (retraso 0 o 1)
# para que aprenda a predecir si un envio va a llegar tarde.
# Random Forest = un monton de arboles de decision que votan.
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# Aqui uso la lista de variables de config.py y el interruptor para cargar el modelo.
from config import VARIABLES, REENTRENAR

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def entrenar_random_forest(datos):

    print("\n" + "=" * 65)
    print("ACTIVIDAD 2: RANDOM FOREST")
    print("=" * 65)

    # Variables independientes, lo que el modelo ve para decidir.
    # La lista viene de config.py.

    X = datos[VARIABLES]

    # Variable objetivo, lo que se quiere que adivine.

    y = datos["retraso"]

    # Se parten los datos, 80% para que aprenda y 20% para examinarlo.
    # Se examina con datos que nunca vio, si no seria hacer trampa.
    # stratify mantiene la misma proporcion de retrasos en los dos lados.

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,     # 20% para prueba
        random_state=42,    # para que la reparticion salga siempre igual
        stratify=y
    )

    print("Entrenamiento:", len(X_train))
    print("Prueba:", len(X_test))

    # Le agregue este if else para que si ya existe el modelo solo lo cargue
    # en vez de tardarse varios minutos entrenando otra vez.
    ruta_modelo = "modelos/random_forest.joblib"

    # Si ya hay un modelo guardado, se carga y se ahorra el entrenamiento.

    if os.path.exists(ruta_modelo) and not REENTRENAR:

        print("\nCARGANDO MODELO GUARDADO...")

        modelo_rf = joblib.load(ruta_modelo)

    else:

        # Se arma el modelo.

        modelo_rf = RandomForestClassifier(
            n_estimators=100,           # 100 arboles que van a votar
            max_depth=18,               # cada arbol hace maximo 18 preguntas seguidas
            min_samples_split=10,       # no divide grupos de menos de 10 envios
            min_samples_leaf=5,         # cada respuesta final necesita minimo 5 envios
            class_weight="balanced",    # le da mas peso a la clase con menos casos
            random_state=42,
            n_jobs=-1                   # usa todos los nucleos del procesador
        )
        # max_depth, min_samples_split y min_samples_leaf sirven para
        # que los arboles no se memoricen los datos, eso seria sobreajuste.

        # A entrenar, aqui cada arbol aprende sus preguntas.

        print("\nENTRENANDO MODELO...")

        modelo_rf.fit(X_train, y_train)

        # Se guarda el modelo ya entrenado para la proxima vez.

        joblib.dump(modelo_rf, ruta_modelo)

    # Se le pide que adivine el 20% de prueba, da 0 o 1 por envio.

    predicciones = modelo_rf.predict(X_test)

    # Tambien la probabilidad de retraso, es decir el porcentaje de arboles que voto retraso.
    # Se queda con la columna de la clase 1, que es retraso.

    probabilidades = modelo_rf.predict_proba(X_test)[:, 1]

    # Que tan bien le fue, se compara lo que dijo contra lo real.

    accuracy = accuracy_score(y_test, predicciones)     # porcentaje de aciertos en total

    precision = precision_score(                        # de los que dijo retraso,
        y_test, predicciones, zero_division=0           # cuantos si eran retraso
    )

    recall = recall_score(                              # de los retrasos reales,
        y_test, predicciones, zero_division=0           # cuantos detecto
    )

    f1 = f1_score(                                      # mezcla de precision y recall
        y_test, predicciones, zero_division=0
    )
    # zero_division es para que no truene si alguna division da entre 0.

    print("\nRESULTADOS RANDOM FOREST")

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)

    # El reporte trae las mismas metricas pero separadas por clase.
    # Como casi el 91% son retrasos la accuracy sola engaña,
    # aqui se ve si tambien le atina a los que llegan a tiempo.

    reporte = classification_report(
        y_test,
        predicciones,
        zero_division=0
    )

    print("\nREPORTE:")
    print(reporte)

    # La matriz de confusion es una tabla de 2x2 de aciertos y errores.
    # Las filas son lo real y las columnas lo que predijo.
    # La diagonal son los aciertos y lo demas son errores.

    matriz = confusion_matrix(
        y_test,
        predicciones,
        labels=[0, 1]
    )

    print("\nMATRIZ DE CONFUSION:")
    print(matriz)

    # Ahora se dibuja como imagen.

    plt.figure(figsize=(7, 5))

    plt.imshow(matriz, cmap="Blues")   # entre mas oscuro el azul mas envios

    plt.title("Matriz de confusion")

    plt.xlabel("Prediccion")
    plt.ylabel("Valor real")

    plt.xticks([0, 1], ["A tiempo", "Retrasado"])
    plt.yticks([0, 1], ["A tiempo", "Retrasado"])

    # Se escribe el numero dentro de cada cuadrito.
    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, matriz[i, j],
                ha="center",
                va="center"
            )

    plt.tight_layout()   # acomoda todo para que no se encime

    plt.savefig(
        "resultados/matriz_confusion.png"
    )

    plt.close()   # se cierra la grafica para no gastar memoria

    # Importancia de variables, cuales uso mas el modelo para decidir.
    # Deberia salir la distancia arriba y el peso hasta abajo,
    # igual que en la formula de generar_datos.py.

    importancias = pd.DataFrame({
        "variable": VARIABLES,
        "importancia": modelo_rf.feature_importances_
    }).sort_values(
        "importancia",
        ascending=False     # de la mas importante a la menos
    )

    print("\nIMPORTANCIA DE VARIABLES:")
    print(importancias)

    importancias.to_csv(
        "resultados/importancia_variables.csv",
        index=False
    )

    # Al return le meti tambien el modelo porque despues hice el formulario
    # para predecir envios nuevos.
    # Se regresan los resultados para que Flask los pueda mostrar.
    # El modelo tambien va, para el formulario de prediccion.
    return {
        "modelo": modelo_rf,
        "entrenamiento": len(X_train),
        "prueba": len(X_test),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "reporte": reporte,
        "matriz": matriz,
        "importancias": importancias
    }
