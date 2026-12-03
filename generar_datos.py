# ============================================================
# BLOQUE 2. GENERACION DE DATOS (ACTIVIDAD 1)
#
# Se inventa un millon de envios con valores al azar
# y se decide cuales llegaron tarde segun que tan "riesgosos" son.
# ============================================================

import numpy as np
import pandas as pd

# Aqui meti Spark para la carga masiva del millon de datos.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from config import TOTAL_ENVIOS


def generar_datos():

    print("\nGENERANDO DATOS DE ENVIOS...")

    # Cada variable es una lista de un millon de numeros al azar.
    # uniform da numeros con decimales entre un minimo y un maximo.
    # randint da numeros enteros, el maximo no se incluye y por eso dice 11 y 21.

    distancia_km = np.random.uniform(     # de 1 a 1500 km
        1, 1500, TOTAL_ENVIOS
    )

    peso_kg = np.random.uniform(          # de 0.1 a 40 kg
        0.1, 40, TOTAL_ENVIOS
    )

    trafico = np.random.randint(          # nivel de trafico del 1 al 10
        1, 11, TOTAL_ENVIOS
    )

    preparacion_horas = np.random.uniform(  # de 0.1 a 12 horas
        0.1, 12, TOTAL_ENVIOS
    )

    paquetes = np.random.randint(         # de 1 a 20 paquetes
        1, 21, TOTAL_ENVIOS
    )

    # Luego agregue estas seis variables para que los envios fueran mas realistas.

    paradas = np.random.randint(          # de 1 a 15 paradas en la ruta
        1, 16, TOTAL_ENVIOS
    )

    clima = np.random.randint(            # del 1 soleado al 5 tormenta
        1, 6, TOTAL_ENVIOS
    )

    hora_salida = np.random.randint(      # de las 0 a las 23 horas
        0, 24, TOTAL_ENVIOS
    )

    # Para las de si o no se saca un numero entre 0 y 1 y si es menor
    # que el porcentaje queda en 1. Asi temporada alta sale en una cuarta parte.

    temporada_alta = (
        np.random.random(TOTAL_ENVIOS) < 0.25
    ).astype(int)

    fin_de_semana = (                     # 2 de cada 7 dias
        np.random.random(TOTAL_ENVIOS) < 2 / 7
    ).astype(int)

    fragil = (                            # el 15% de los envios
        np.random.random(TOTAL_ENVIOS) < 0.15
    ).astype(int)

    # La hora no sube el riesgo parejo, lo que importa es si sale en hora pico,
    # de 7 a 9 de la mañana o de 6 a 8 de la noche.
    # Esto solo se usa en la formula, al modelo se le pasa la hora tal cual
    # para que el Random Forest descubra solito que esas horas son peores.

    hora_pico = (
        ((hora_salida >= 7) & (hora_salida <= 9))
        | ((hora_salida >= 18) & (hora_salida <= 20))
    ).astype(int)

    # Puntuacion de riesgo, entre mas alta mas probable que llegue tarde.
    # El -5.0 es el punto de partida o intercepto.
    # En la p28 era -3.8, pero al sumar las variables nuevas los retrasos subian
    # a casi 95%, asi que lo baje a -5.0 para que se quedara en 91% como antes.
    # Cada numero que multiplica dice que tanto pesa esa variable,
    # la distancia pesa mucho y el peso casi nada.
    # Las restas como trafico menos 5 marcan lo normal,
    # trafico arriba de 5 suma riesgo, abajo de 5 resta.

    puntuacion = (
        -5.0
        + 0.85 * (distancia_km / 100)       # cada 100 km suma 0.85
        + 0.32 * (trafico - 5)
        + 0.55 * (preparacion_horas - 2)
        + 0.08 * ((peso_kg - 20) / 5)
        + 0.18 * (paquetes - 2)
        + 0.12 * (paradas - 5)              # cada parada extra suma un poco
        + 0.35 * (clima - 2)                # entre peor clima mas riesgo
        + 0.60 * hora_pico                  # salir en hora pico
        + 0.70 * temporada_alta             # la que mas pesa de las nuevas
        + 0.40 * fin_de_semana              # hay menos personal
        + 0.30 * fragil                     # se maneja con mas cuidado
    )

    # La puntuacion puede salir de cualquier numero, negativo o muy alto.
    # Con esta formula, la sigmoide, se vuelve una probabilidad de 0 a 1.

    probabilidad = 1 / (1 + np.exp(-puntuacion))

    # Ahora si se decide quien llego tarde, es como tirar un dado.
    # Se saca un numero al azar entre 0 y 1 y si es menor que su
    # probabilidad el envio queda con retraso 1, si no queda en 0.
    # Asi un envio con 95% casi siempre se retrasa, pero no siempre.

    retraso = (
        np.random.random(TOTAL_ENVIOS) < probabilidad
    ).astype(int)   # se pasa de True y False a 1 y 0

    # Se junta todo en una tabla de Pandas.

    datos = pd.DataFrame({
        "distancia_km": distancia_km,
        "peso_kg": peso_kg,
        "trafico": trafico,
        "preparacion_horas": preparacion_horas,
        "paquetes": paquetes,
        "paradas": paradas,
        "clima": clima,
        "hora_salida": hora_salida,
        "temporada_alta": temporada_alta,
        "fin_de_semana": fin_de_semana,
        "fragil": fragil,
        "retraso": retraso
    })

    # Se revisan los datos.

    print("\nPRIMEROS REGISTROS:")
    print(datos.head())             # las primeras 5 filas

    print("\nINFORMACION:")
    print(datos.info())             # columnas, tipos y si hay vacios

    print("\nRESUMEN:")
    print(datos.describe())         # promedio, minimo, maximo, etc.

    print("\nDISTRIBUCION DE RETRASOS:")
    print(datos["retraso"].value_counts())   # cuantos 0 y cuantos 1

    # Se guarda la tabla en un CSV por si se quiere abrir despues.

    datos.to_csv(
        "datos/envios_logistica.csv",
        index=False     # para que no guarde la columna del numero de fila
    )

    print("\nDATOS GENERADOS:", len(datos))

    # Le puse return porque al volverlo funcion los otros archivos necesitaban los datos.
    # Se regresa la tabla para que la usen los demas archivos.
    return datos


# Carga masiva con Spark
# Spark esta hecho para grandes volumenes, reparte el trabajo
# en partes y las procesa en paralelo con todos los nucleos.

# Esta funcion la agregue para cargar el millon de envios en Spark
# y tambien guardarlos en Parquet, que pesa menos que el CSV.
def cargar_en_spark(datos):

    print("\nCARGANDO EL MILLON DE ENVIOS EN SPARK...")

    # Se enciende Spark en esta compu.
    # local con asterisco hace que use todos los nucleos.
    # arrow pasa los datos de Pandas a Spark mucho mas rapido.
    spark = (
        SparkSession.builder
        .appName("LOGISTICA_MEXICANA")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )

    # Se esconden los mensajes internos de Spark y solo salen los errores.
    spark.sparkContext.setLogLevel("ERROR")

    # Se pasa la tabla de Pandas a Spark.
    df_spark = spark.createDataFrame(datos)

    # Se cuenta cuantos registros cargo.
    total = df_spark.count()

    print("Registros en Spark:", total)

    # Cuantos envios llegaron a tiempo y cuantos con retraso.
    por_retraso = (
        df_spark.groupBy("retraso")
        .count()
        .orderBy("retraso")
    )

    por_retraso.show()

    # Por cada nivel de trafico, cuantos envios hay y que porcentaje se retraso.
    por_trafico = (
        df_spark.groupBy("trafico")
        .agg(
            F.count("*").alias("envios"),
            F.round(F.avg("retraso") * 100, 2).alias("porcentaje_retraso")
        )
        .orderBy("trafico")
    )

    por_trafico.show()

    # Se guarda en Parquet, que es un formato comprimido mas ligero y rapido que el CSV.
    # Con overwrite si ya existe lo reemplaza.
    df_spark.write.mode("overwrite").parquet("datos/envios_parquet")

    print("Datos guardados en Parquet: datos/envios_parquet")

    # Se pasan los resumenes a Pandas para mostrarlos en Flask.
    resumen = {
        "total": total,
        "por_retraso": por_retraso.toPandas(),
        "por_trafico": por_trafico.toPandas()
    }

    # Se apaga Spark para liberar memoria.
    spark.stop()

    return resumen
