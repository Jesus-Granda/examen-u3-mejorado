# ============================================================
# BLOQUE 1. CONFIGURACION GENERAL
#
# Aqui van las cosas que usan todos los demas archivos:
# la semilla, cuantos envios se quieren, las carpetas, etc.
# Los otros archivos lo importan, asi que esto corre primero.
# ============================================================

import os
import numpy as np
import torch
import matplotlib

# Esto lo puse cuando arme la pagina con Flask, porque las graficas marcaban error.
# Se le dice a matplotlib que solo guarde las graficas como imagen
# y que no intente abrir ventanitas. Si no, Flask se puede trabar.
matplotlib.use("Agg")

# Luego vi que si lo corria desde otra carpeta no salian las imagenes, por eso agregue esto.
# Se cambia a la carpeta donde esta este archivo.
# Asi las carpetas datos, modelos y resultados siempre se crean aqui
# aunque se le de Run desde otra carpeta.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# La semilla hace que el azar salga siempre igual.
# Si se corre el programa 10 veces, salen los mismos datos.
np.random.seed(42)
torch.manual_seed(42)

# Cuantos envios se van a inventar, un millon como pide el examen.
TOTAL_ENVIOS = 1_000_000

# Me di cuenta que esta lista estaba repetida en Random Forest y K-Means, asi que la deje aqui una sola vez.
# Estas son las variables independientes que usan Random Forest, K-Means y el formulario.
# Se escriben una sola vez aqui para no repetirlas en cada archivo.
VARIABLES = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes",

    # Despues le agregue estas seis para que se pareciera mas a un centro de distribucion real.
    "paradas",
    "clima",
    "hora_salida",
    "temporada_alta",
    "fin_de_semana",
    "fragil"
]

# Estas solo valen 0 o 1, que es no o si.
# Las puse aparte para que en el formulario salgan como Si y No en vez de un numero.
BINARIAS = ["temporada_alta", "fin_de_semana", "fragil"]

# K-Means usa su propia lista sin las de si o no ni la hora.
# Lo hice asi porque las de 0 y 1 hacian que K-Means partiera los grupos solo por ellas,
# y la hora tampoco va porque las 23 y las 0 quedan lejos aunque esten pegaditas.
VARIABLES_KMEANS = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes",
    "paradas",
    "clima"
]

# Se crean las carpetas donde se guarda todo.
# Con exist_ok si ya existen no marca error.
os.makedirs("datos", exist_ok=True)        # aqui van el CSV y MNIST
os.makedirs("modelos", exist_ok=True)      # los modelos entrenados
os.makedirs("resultados", exist_ok=True)   # graficas y tablas

# Interruptor para la CNN, que es la parte mas tardada.
# En True si la corre y en False se la salta, sirve para probar
# rapido las actividades 1, 2 y 3. Para entregar, se deja en True.

EJECUTAR_CNN = True

# Se me ocurrio este interruptor porque esperar unos 5 minutos cada vez que lo corria era mucho.
# Si ya hay modelos guardados en la carpeta modelos se cargan y no se reentrenan,
# asi arranca mas rapido. En True obliga a entrenar todo de nuevo
# y se usa si se cambian los datos, como el -5.0, o los parametros.
REENTRENAR = False
