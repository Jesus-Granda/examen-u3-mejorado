# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# INTERFAZ VISUAL CON FLASK
# ============================================================

# Este archivo lo hice despues, para ver todo en una pagina web
# en lugar de solo en la terminal.
#
import numpy as np
import pandas as pd

# Flask sirve para armar una pagina web con Python.
# render_template toma el index.html de la carpeta templates y le pone los resultados.
# request trae lo que se escribio en el formulario.
from flask import Flask, render_template, request

from config import EJECUTAR_CNN, VARIABLES, BINARIAS

# Las mismas funciones que usa main.py.
from generar_datos import generar_datos, cargar_en_spark
from random_forest import entrenar_random_forest
from kmeans_envios import segmentar_envios
from cnn import entrenar_cnn, predecir_imagen
from verificacion import verificar


# Las actividades se ejecutan una sola vez al iniciar
# Si ya hay modelos guardados, se cargan y arranca rapido.
# Al entrar o recargar la pagina ya no se vuelve a entrenar.

datos = generar_datos()

# Esto lo arregle porque la tabla de la pagina salia con la columna cluster.
# Los primeros registros se guardan aqui, antes de K-Means,
# porque K-Means despues le agrega la columna cluster.
primeros_registros = datos.head()

resumen_spark = cargar_en_spark(datos)

resultado_rf = entrenar_random_forest(datos)

resultado_kmeans = segmentar_envios(datos)

# Si EJECUTAR_CNN esta en False se la salta y no guarda nada.
resultado_cnn = entrenar_cnn() if EJECUTAR_CNN else None

resultado_verificacion = verificar(datos)


# Con las variables nuevas la tabla de primeros registros ya no cabia.
# Esta funcion cambia los guiones bajos por espacios en los encabezados,
# asi un nombre largo como preparacion_horas se puede partir en dos renglones.
def sin_guiones(tabla):
    return tabla.rename(columns=lambda nombre: nombre.replace("_", " "))


# La pagina

# Se crea la app.
# El HTML esta en la carpeta templates y Flask la encuentra solo.
# Con static_folder el navegador puede pedir las graficas
# que estan en la carpeta resultados.
app = Flask(
    __name__,
    static_folder="resultados",
    static_url_path="/resultados"
)


# Esta es la pagina principal, la que se abre en http://127.0.0.1:5000
# GET es cuando solo se abre la pagina y POST cuando se envia el formulario.
@app.route("/", methods=["GET", "POST"])
def inicio():

    # Valores de ejemplo que salen ya escritos en el formulario.
    valores = {
        "distancia_km": 500,
        "peso_kg": 20,
        "trafico": 8,
        "preparacion_horas": 4,
        "paquetes": 5,
        "paradas": 5,
        "clima": 2,
        "hora_salida": 14,
        "temporada_alta": 0,
        "fin_de_semana": 0,
        "fragil": 0
    }

    # Cuando agregue las variables nuevas le puse minimo y maximo a cada casilla,
    # asi no se puede escribir algo como clima 50.
    limites = {
        "distancia_km": (1, 1500),
        "peso_kg": (0.1, 40),
        "trafico": (1, 10),
        "preparacion_horas": (0.1, 12),
        "paquetes": (1, 20),
        "paradas": (1, 15),
        "clima": (1, 5),
        "hora_salida": (0, 23)
    }

    probabilidad = None

    # Luego se me ocurrio un formulario para probar envios nuevos
    # y ver su probabilidad de retraso.
    # Si se envio el formulario, se predice ese envio.
    if request.method == "POST":

        # Se lee cada variable del formulario como numero.
        for variable in VARIABLES:
            valores[variable] = float(request.form[variable])

        # Se arma una tabla de una sola fila, con las columnas en el mismo orden.
        nuevo_envio = pd.DataFrame([valores])[VARIABLES]

        # Se toma la unica fila y la columna de la clase 1, que es retraso.
        probabilidad = resultado_rf["modelo"].predict_proba(nuevo_envio)[0][1]

    # Y al final agregue que se pueda elegir que imagen ve la CNN o una al azar.
    # Aqui se predice la imagen que se eligio en la pagina.
    imagen_cnn = None

    if resultado_cnn:

        total_imagenes = len(resultado_cnn["prueba"])

        # El numero de imagen viene en la direccion y si no viene se usa la 0.
        indice = request.args.get("imagen", default=0, type=int)

        # Si se pico el boton de al azar se elige cualquier imagen.
        if request.args.get("azar"):
            indice = int(np.random.default_rng().integers(0, total_imagenes))

        # Se asegura que quede entre 0 y 9999.
        indice = max(0, min(indice, total_imagenes - 1))

        imagen_cnn = predecir_imagen(
            resultado_cnn["modelo"],
            resultado_cnn["prueba"],
            indice,
            resultado_cnn["dispositivo"]
        )

    # Aqui se le mandan los resultados al HTML.
    # to_html convierte una tabla de Pandas en tabla de HTML.
    # round deja 2 decimales para que se lea mejor.
    return render_template(
        "index.html",
        total=len(datos),
        porcentaje_retraso=datos["retraso"].mean() * 100,   # porcentaje de envios con retraso
        primeros=sin_guiones(primeros_registros.round(2)).to_html(),
        resumen=sin_guiones(datos.describe().round(2)).to_html(),
        spark=resumen_spark,
        por_retraso=resumen_spark["por_retraso"].rename(columns={"count": "envios"}).to_html(index=False),
        por_trafico=resumen_spark["por_trafico"].to_html(index=False),
        rf=resultado_rf,
        importancias=resultado_rf["importancias"].round(4).to_html(index=False),
        variables=VARIABLES,
        binarias=BINARIAS,
        limites=limites,
        valores=valores,
        probabilidad=probabilidad,
        # Con reset_index el cluster pasa a ser columna normal
        # y el encabezado ya no sale en dos renglones.
        conteo=resultado_kmeans["conteo"].rename("envios").reset_index().to_html(index=False),
        perfil=sin_guiones(resultado_kmeans["perfil"].round(2).reset_index()).to_html(index=False),
        cnn=resultado_cnn,
        imagen_cnn=imagen_cnn,
        ver=resultado_verificacion
    )


# Esto solo corre cuando se ejecuta python app.py directamente.
# debug va en False para que no entrene todo dos veces al arrancar.
if __name__ == "__main__":
    print("\nAbrir en el navegador: http://127.0.0.1:5000")
    app.run(debug=False)
