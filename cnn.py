# ============================================================
# BLOQUE 5. APRENDIZAJE PROFUNDO: CNN (ACTIVIDAD 4)
#
# Una red neuronal convolucional que aprende a reconocer
# numeros escritos a mano. Se usa MNIST: 70,000 imagenes
# de numeros del 0 al 9 de 28x28 pixeles, escritos por personas.
# ============================================================

import os
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Esto lo agregue para poder cargar los pesos ya guardados.
from config import REENTRENAR


# Asi esta armada la red

class RedCNN(nn.Module):

    # Aqui solo se declaran las capas, que son como las piezas de la red.
    def __init__(self):

        super().__init__()

        # La primera capa convolucional pasa 32 filtros de 3x3 por la imagen
        # buscando cosas simples como bordes y lineas.
        # El 1 es porque la imagen entra en blanco y negro, con un solo canal.
        # padding le pone un borde para que la imagen no se encoja.
        self.conv1 = nn.Conv2d(
            1, 32, 3, padding=1
        )

        # La segunda capa usa 64 filtros para juntar esos bordes
        # y encontrar formas mas complejas como curvas y trazos del numero.
        self.conv2 = nn.Conv2d(
            32, 64, 3, padding=1
        )

        # MaxPool reduce la imagen a la mitad y se queda con lo mas fuerte.
        self.pool = nn.MaxPool2d(2)

        # ReLU deja pasar lo positivo y lo negativo lo vuelve 0.
        # Es lo que le permite a la red aprender cosas no lineales.
        self.relu = nn.ReLU()

        # Esta capa normal recibe todo lo que encontraron los filtros.
        # Son 64 filtros por una imagen que quedo de 7x7
        # porque los dos MaxPool la bajan de 28 a 14 y luego a 7.
        self.fc1 = nn.Linear(
            64 * 7 * 7, 128
        )

        # La capa final tiene 10 salidas, una por cada numero del 0 al 9.
        self.fc2 = nn.Linear(
            128, 10
        )

    # Aqui se dice en que orden pasa la imagen por las capas.
    def forward(self, x):

        # Primero la convolucion, luego relu y luego pool, aqui pasa de 28x28 a 14x14
        x = self.pool(
            self.relu(self.conv1(x))
        )

        # Lo mismo con la segunda, aqui pasa de 14x14 a 7x7
        x = self.pool(
            self.relu(self.conv2(x))
        )

        # Se aplana, es decir los valores se acomodan en una sola fila larga de numeros.
        x = x.view(x.size(0), -1)

        x = self.relu(self.fc1(x))

        # Regresa 10 puntajes y el mas alto es el numero que cree que es.
        return self.fc2(x)


def entrenar_cnn():

    print("\n" + "=" * 65)
    print("ACTIVIDAD 4: CNN")
    print("=" * 65)

    # Se usa la tarjeta de video si hay una compatible
    # y si no se usa el procesador. En esta laptop sale CPU.

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", dispositivo)

    if dispositivo.type == "cuda":
        print(torch.cuda.get_device_name(0))

    # Asi se prepara cada imagen antes de meterla a la red.
    # ToTensor la convierte a tensor y deja los pixeles entre 0 y 1.
    # Normalize la centra con el promedio 0.1307 y la
    # desviacion 0.3081 de MNIST, asi la red aprende mas facil.

    transformacion = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.1307,),
            (0.3081,)
        )
    ])

    # Se descarga MNIST, solo la primera vez y necesita internet.
    # Con train en True salen 60,000 imagenes para aprender
    # y con train en False salen 10,000 para examinarla.

    entrenamiento = datasets.MNIST(
        "datos/MNIST",
        train=True,
        download=True,
        transform=transformacion
    )

    prueba = datasets.MNIST(
        "datos/MNIST",
        train=False,
        download=True,
        transform=transformacion
    )

    # Los DataLoader le van pasando las imagenes a la red en grupos llamados lotes.
    # shuffle revuelve las de entrenamiento en cada vuelta.

    cargador_entrenamiento = DataLoader(
        entrenamiento,
        batch_size=128,     # 128 imagenes por lote
        shuffle=True
    )

    cargador_prueba = DataLoader(
        prueba,
        batch_size=256,
        shuffle=False
    )

    # Se crea la red y se manda al CPU o GPU.

    modelo_cnn = RedCNN().to(dispositivo)

    # Igual que en los otros modelos, si ya hay pesos guardados solo se cargan,
    # aqui es donde mas se nota porque la CNN es lo mas tardado.
    ruta_pesos = "modelos/cnn_logistica.pth"

    # Si ya hay pesos guardados, se cargan y se ahorra el entrenamiento.

    if os.path.exists(ruta_pesos) and not REENTRENAR:

        print("\nCARGANDO PESOS GUARDADOS...")

        modelo_cnn.load_state_dict(
            torch.load(ruta_pesos, map_location=dispositivo)
        )

    else:

        # La funcion de perdida mide que tan mal le atino, entre mas baja mejor.
        perdida = nn.CrossEntropyLoss()

        # El optimizador Adam es el que va ajustando la red para que se equivoque menos.
        # lr es el learning rate, que tan grandes son los ajustes en cada paso.
        optimizador = optim.Adam(
            modelo_cnn.parameters(),
            lr=0.001
        )

        # Entrenamiento

        # Una epoca es cuando la red ve las 60,000 imagenes una vez, aqui son 5 vueltas.
        EPOCAS = 5

        for epoca in range(EPOCAS):

            modelo_cnn.train()   # modo entrenamiento

            perdida_total = 0

            for imagenes, etiquetas in cargador_entrenamiento:

                imagenes = imagenes.to(dispositivo)

                etiquetas = etiquetas.to(dispositivo)

                # 1. Se borran los calculos del lote anterior.
                optimizador.zero_grad()

                # 2. La red intenta adivinar.
                salidas = modelo_cnn(imagenes)

                # 3. Se mide que tanto se equivoco.
                error = perdida(salidas, etiquetas)

                # 4. Se calcula hacia donde hay que corregir, esto es la retropropagacion.
                error.backward()

                # 5. Se ajusta un poco la red.
                optimizador.step()

                perdida_total += error.item()

            # Perdida promedio de esta vuelta, deberia ir bajando.
            print(
                f"Epoca {epoca + 1}: "
                f"Perdida {perdida_total / len(cargador_entrenamiento):.4f}"
            )

        # Se guardan los pesos de la red, es decir lo que aprendio, para la proxima vez.

        torch.save(modelo_cnn.state_dict(), ruta_pesos)

    # Evaluacion, se le hace el examen con las 10,000 de prueba

    modelo_cnn.eval()   # modo examen, ya no aprende

    correctos = 0

    total = 0

    # Con no_grad no calcula correcciones y solo predice, es mas rapido.
    with torch.no_grad():

        for imagenes, etiquetas in cargador_prueba:

            imagenes = imagenes.to(dispositivo)

            etiquetas = etiquetas.to(dispositivo)

            salidas = modelo_cnn(imagenes)

            # argmax se queda con el numero que saco el puntaje mas alto.
            predicciones_cnn = salidas.argmax(dim=1)

            # Se cuenta cuantas le atino en este lote.
            correctos += (
                predicciones_cnn == etiquetas
            ).sum().item()

            total += etiquetas.size(0)

    # La precision de la red son los aciertos entre el total.
    accuracy_cnn = correctos / total

    print(
        "\nACCURACY CNN:",
        round(accuracy_cnn * 100, 2),
        "%"
    )

    # Prediccion de una sola imagen

    # Se toma la primera imagen de prueba, que en MNIST es un 7.
    # Para probar otra se cambia el 0 por otro numero del 0 al 9999.
    imagen, etiqueta_real = prueba[0]

    with torch.no_grad():

        # unsqueeze es porque la red espera un lote, asi que se hace
        # un lote de una sola imagen.
        entrada = imagen.unsqueeze(0).to(dispositivo)

        salida = modelo_cnn(entrada)

        prediccion = salida.argmax(dim=1).item()

    print("\nPREDICCION CNN")

    print("Numero real:", etiqueta_real)

    print("Numero reconocido:", prediccion)

    # Se guarda la imagen con lo real vs lo que predijo.

    plt.figure(figsize=(5, 5))

    # Se deshace la normalizacion
    # para que la imagen se vea normal.
    plt.imshow(
        imagen.squeeze().numpy() * 0.3081 + 0.1307,
        cmap="gray"
    )

    plt.title(
        f"Real: {etiqueta_real} | Predicho: {prediccion}"
    )

    plt.axis("off")   # sin ejes, solo la imagen

    plt.savefig(
        "resultados/prediccion_cnn.png"
    )

    plt.close()

    # Al return le sume el modelo y las imagenes para poder elegir otra desde la pagina.
    # Se regresan los resultados para Flask.
    # El modelo y las imagenes de prueba tambien van,
    # para poder elegir otra imagen desde la pagina.
    return {
        "dispositivo": str(dispositivo),
        "accuracy": accuracy_cnn,
        "real": etiqueta_real,
        "prediccion": prediccion,
        "modelo": modelo_cnn,
        "prueba": prueba
    }


# Predecir cualquier imagen, esta la usa la pagina

# Esta funcion se me ocurrio porque siempre salia el mismo 7,
# ahora se elige cualquier imagen y tambien se ve que tan segura esta la red.
def predecir_imagen(modelo_cnn, prueba, indice, dispositivo):

    # Se toma la imagen que se eligio, del 0 al 9999.
    imagen, etiqueta_real = prueba[indice]

    modelo_cnn.eval()

    with torch.no_grad():

        salida = modelo_cnn(imagen.unsqueeze(0).to(dispositivo))

        # softmax convierte los 10 puntajes en probabilidades que suman 1.
        probabilidades = torch.softmax(salida, dim=1)[0]

        prediccion = probabilidades.argmax().item()

        # Que tan segura esta la red de su respuesta.
        confianza = probabilidades[prediccion].item()

    # Se guarda la imagen para mostrarla en la pagina.
    plt.figure(figsize=(4, 4))

    plt.imshow(
        imagen.squeeze().numpy() * 0.3081 + 0.1307,
        cmap="gray"
    )

    plt.title(f"Real: {etiqueta_real} | Predicho: {prediccion}")

    plt.axis("off")

    plt.savefig("resultados/cnn_elegida.png")

    plt.close()

    return {
        "indice": indice,
        "real": etiqueta_real,
        "prediccion": prediccion,
        "confianza": confianza
    }
