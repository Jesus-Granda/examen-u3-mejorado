# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# VERSION 2: PROGRAMA MODULAR
#
# Primero separe la p28 en modulos (un archivo por actividad)
# para que cada parte se entendiera y se pudiera probar por separado.
#
# Este es el "director de orquesta": no hace nada por si solo,
# solo llama a cada archivo en orden. Todo sale en la terminal.
# Se corre con: python main.py
# ============================================================

# Se trae el interruptor de la CNN desde config.py.
# Importar config tambien pone la semilla y crea las carpetas.
from config import EJECUTAR_CNN

# Se trae la funcion de cada actividad desde su archivo.
from generar_datos import generar_datos, cargar_en_spark
from random_forest import entrenar_random_forest
from kmeans_envios import segmentar_envios
from cnn import entrenar_cnn
from verificacion import verificar


print("=" * 65)
print("SISTEMA INTELIGENTE DE LOGISTICA")
print("LOGISTICA MEXICANA S.A. DE C.V.")
print("=" * 65)

# Actividad 1, se inventa el millon de envios.
datos = generar_datos()

# Despues le agregue la carga masiva con Spark.
# Se carga el millon de envios en Spark.
cargar_en_spark(datos)

# Actividad 2, se entrena el Random Forest con esos datos.
entrenar_random_forest(datos)

# Actividad 3, se agrupan los envios con K-Means.
segmentar_envios(datos)

# Actividad 4, la CNN, solo si el interruptor esta en True.
if EJECUTAR_CNN:
    entrenar_cnn()

# Al final se revisa que todo este bien.
verificar(datos)

print("\nPROYECTO FINALIZADO.")
