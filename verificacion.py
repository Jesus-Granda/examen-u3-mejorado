# ============================================================
# BLOQUE 6. VERIFICACION GENERAL
#
# Se revisa al final que todo haya salido bien.
# Si algo esta mal, el programa se detiene con un error.
# ============================================================

from config import TOTAL_ENVIOS


def verificar(datos):

    print("\n" + "=" * 65)
    print("VERIFICACION GENERAL")
    print("=" * 65)

    # Se muestra un resumen rapido.

    print("Total de registros:", len(datos))

    print("Columnas:", list(datos.columns))

    # isnull marca las celdas vacias y los dos sum las cuentan todas.
    print(
        "Valores nulos:",
        datos.isnull().sum().sum()
    )

    # nunique dice cuantos valores distintos hay, deberian ser 3 grupos.
    print(
        "Cantidad de clusters:",
        datos["cluster"].nunique()
    )

    # assert quiere decir asegurate de que esto sea cierto.
    # Si alguno es falso, el programa se detiene con AssertionError.

    assert len(datos) == TOTAL_ENVIOS               # que sean el millon completo

    assert datos.isnull().sum().sum() == 0          # que no haya vacios

    assert datos["cluster"].nunique() == 3          # que K-Means hizo 3 grupos

    assert datos["retraso"].isin([0, 1]).all()      # que retraso solo tenga 0 y 1

    # Si llego hasta aqui, todo paso.
    print("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")

    # Le puse return para mostrar la verificacion en la pagina.
    # Se regresa el resumen para Flask.
    return {
        "registros": len(datos),
        "columnas": list(datos.columns),
        "nulos": int(datos.isnull().sum().sum()),
        "clusters": int(datos["cluster"].nunique())
    }
