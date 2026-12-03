# Sistema inteligente para un centro de distribucion

Examen de la Unidad 3 de Fundamentos de Inteligencia Artificial.
Logistica Mexicana S.A. de C.V.

Es la version modular del examen resuelto `p28examenunidad3.py`, separada en un archivo por actividad,
con carga masiva en Spark y una interfaz web con Flask.

## Actividades

| Archivo | Que hace |
|---|---|
| `config.py` | semilla, carpetas, lista de variables e interruptores |
| `generar_datos.py` | Actividad 1, genera 1,000,000 de envios con NumPy y Pandas y los carga en Spark |
| `random_forest.py` | Actividad 2, predice si un envio llega con retraso |
| `kmeans_envios.py` | Actividad 3, agrupa los envios en 3 grupos |
| `cnn.py` | Actividad 4, red neuronal que reconoce numeros escritos a mano con MNIST |
| `verificacion.py` | revisa que todo haya salido bien |
| `main.py` | corre todo en la terminal |
| `app.py` y `templates/index.html` | la pagina web con Flask |

## Variables de cada envio

distancia_km, peso_kg, trafico, preparacion_horas, paquetes, paradas, clima, hora_salida,
temporada_alta, fin_de_semana y fragil. La variable a predecir es retraso, que vale 1 si llego tarde y 0 si no.

## Lo que se agrego respecto a la p28

- Separado en modulos
- Carga masiva con Spark y guardado en Parquet
- Interfaz web con Flask
- Formulario para probar un envio nuevo
- Los modelos guardados se cargan en vez de entrenar cada vez
- Se puede elegir la imagen que ve la CNN o una al azar
- Grafica de K-Means mas clara
- Seis variables nuevas en los envios

## Como correrlo

Se necesita Python 3 y Java para Spark.

```bash
pip install -r requirements.txt
```

Para la version de PyTorch sin tarjeta de video:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Version en terminal:

```bash
python main.py
```

Version web, se abre en http://127.0.0.1:5000

```bash
python app.py
```

La primera vez entrena todos los modelos y descarga MNIST, asi que tarda unos minutos.
Despues los carga de la carpeta modelos y arranca mas rapido.
