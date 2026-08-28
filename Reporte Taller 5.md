# Taller 5: Empaquetamiento

**Autor:** German Rodríguez
**Curso:** MAIA 4401 — MLOps
**Fecha:** Agosto 2026

---

## Resumen

En este taller se empaqueta un modelo de analítica (clasificador de *churn* bancario)
como un paquete Python instalable (`.whl`), usando **tox** para automatizar el
entrenamiento y las pruebas, y desplegándolo en una máquina virtual de **AWS EC2**
(Ubuntu 24.04). A lo largo del desarrollo se realizaron las siguientes actividades:

- Ejecución y análisis del cuaderno `bank-churners-train-test.ipynb` (Random Forest).
- Estudio de la estructura de empaquetamiento provista en `package-src` (setup.py,
  tox.ini, pipeline, validación de datos, pruebas y requerimientos).
- Lanzamiento y configuración de una instancia **AWS EC2** (`t3.small`, Ubuntu 24.04, 20 GB).
- Creación del repositorio en GitHub con la estructura `package-src/` + `test/`.
- Ejecución de los ambientes de tox `train` y `test_package`.
- Construcción del paquete con `build` (archivos `.tar.gz` y `.whl`) e instalación.
- Ejecución del script `test-package.py` con el paquete instalado.
- Modificación del modelo vía `config.yml`, versionamiento a `0.0.2` y repetición del
  flujo de empaquetamiento.

---

# 1. Desarrollo del modelo (Parte 1)

Se ejecutó y analizó en detalle el cuaderno `bank-churners-train-test.ipynb` con los
datos `BankChurn.csv`. El cuaderno representa el resultado final del proceso de
exploración que condujo al modelo entrenado y probado.

**Pasos principales del cuaderno:**

- **Importación de librerías**: `numpy`, `pandas`, `scikit-learn` (`MinMaxScaler`,
  `RandomForestClassifier`, `train_test_split`, `metrics`).
- **Carga de datos** y análisis exploratorio (tasa de *churn*, duplicados, faltantes,
  tipos de datos).
- **Preprocesamiento**: codificación de `Gender` y `Attrition_Flag` a numérico,
  one-hot encoding de categóricas y escalamiento MinMax de numéricas.
- **Selección de características** (9 features) y entrenamiento de un `RandomForestClassifier`.
- **Evaluación**: accuracy, precision, recall, F1, ROC-AUC, matriz de confusión y
  validación cruzada.
- Entrenamiento de un **modelo simplificado** con 3 características.

![Cuaderno bank-churners-train-test.ipynb ejecutado, mostrando las métricas del modelo](imgs/t5-01-notebook.png)

*Figura 1.1 — Ejecución del cuaderno y métricas del modelo.*

---

# 2. Preparación del empaquetamiento (Parte 2)

Se descomprimió `package-src.zip` y se estudió su estructura. El paquete contiene
esencialmente los mismos pasos del cuaderno, pero organizados para empaquetamiento:

| Archivo / carpeta | Rol |
|---|---|
| `setup.py` | Metadatos del paquete (nombre, versión, dependencias). |
| `tox.ini` | Define los ambientes `train`, `test_package` y `checks`. |
| `model/train_pipeline.py` | Entrena el modelo usando `pipeline.py` y lo guarda. |
| `model/predict.py` | Realiza predicciones usando el pipeline y la validación. |
| `model/pipeline.py` | Define el pipeline de transformación de datos + modelo. |
| `config.yml` | Parámetros clave (features, hiperparámetros). |
| `processing/validation.py` | Esquemas `DataInputSchema` y `MultipleDataInputs`. |
| `requirements/` | Dependencias del paquete, de prueba y de tipos. |
| `tests/` | `conftest.py` (configuración) y `test_prediction.py` (prueba unitaria). |

**Dependencias del paquete (`requirements/requirements.txt`):**

```
numpy==2.4.6
pandas>=2.2.3,<3.0.0
scikit-learn>=1.9.0,<1.10.0
joblib>=1.5.3,<2.0.0
pydantic>=1.10.0,<2.0.0
strictyaml>=1.7.0,<2.0.0
feature-engine>=1.8.3,<2.0.0
```

**Ambientes clave de `tox.ini`:**

- `train`: ejecuta `python model/train_pipeline.py` (entrena y guarda el modelo).
- `test_package`: entrena y luego corre las pruebas con `pytest tests/`.

---

# 3. Empaquetamiento (Parte 3)

## 3.1 Lanzamiento de la instancia EC2

Se lanzó una instancia en AWS EC2 (`t3.small`, Ubuntu 24.04, 20 GB de disco).

- **IP pública:** `<COMPLETAR_IP>`

![Consola de AWS EC2 con la instancia en ejecución y el usuario de AWS visible](imgs/t5-02-ec2-console.png)

*Figura 3.1 — Consola de AWS EC2 con la máquina en ejecución (numeral 3.1 — 5 pts).*

## 3.2 Creación del repositorio en GitHub

Se creó un repositorio en GitHub y se clonó localmente. Se descomprimió
`package-src.zip` en su interior y se creó la carpeta `test/` con `test-package.py` y
`bankchurn_test.csv`. La estructura del repositorio quedó así:

```
repo/
├── package-src/
│   ├── model/
│   ├── requirements/
│   └── tests/
└── test/
    ├── test-package.py
    └── bankchurn_test.csv
```

```bash
git add .
git commit -m "Estructura inicial: package-src + test"
git push
```

## 3.3 Conexión a la máquina virtual

```bash
ssh -i llave.pem ubuntu@<COMPLETAR_IP>
```

![Terminal con la conexión SSH exitosa a la máquina virtual](imgs/t5-03-ssh.png)

*Figura 3.3 — Conexión SSH exitosa a la VM (numeral 3.3 — 5 pts).*

## 3.4 – 3.7 Configuración del entorno en la VM

```bash
sudo apt update
sudo apt install python3-pip
sudo apt install zip unzip
sudo apt install python3.12-venv
```

## 3.8 – 3.9 Creación y activación del ambiente virtual

```bash
python3 -m venv /home/ubuntu/env-tox
source env-tox/bin/activate
```

## 3.10 Clonación del repositorio en la VM

```bash
git clone <URL_DEL_REPOSITORIO>
cd <NOMBRE_DEL_REPO>
ls            # verificar que existan package-src/ y test/
```

## 3.11 Instalación de tox

```bash
pip install tox
sudo apt-get install tox
export PATH=$PATH:/home/ubuntu/.local/bin
tox --version   # verificar versión 4
```

## 3.12 Ejecución del ambiente de entrenamiento (`tox run -e train`)

```bash
cd package-src
tox run -e train
```

Este comando crea un ambiente virtual aislado, instala las dependencias de prueba y
ejecuta `model/train_pipeline.py`, que entrena el modelo y lo guarda.

![Salida del comando tox run -e train con todas las pruebas superadas](imgs/t5-04-tox-train.png)

*Figura 3.12 — Salida de `tox run -e train` (numeral 3.12 — 10 pts).*

## 3.13 Ejecución del ambiente de prueba (`tox run -e test_package`)

```bash
tox run -e test_package
```

Este comando entrena el modelo y luego ejecuta las pruebas unitarias con `pytest`,
incluyendo `test_prediction.py`.

![Salida del comando tox run -e test_package con todas las pruebas superadas](imgs/t5-05-tox-test.png)

*Figura 3.13 — Salida de `tox run -e test_package` (numeral 3.13 — 10 pts).*

## 3.14 Construcción del paquete

```bash
python3 -m pip install --upgrade build
python3 -m build
ls dist/        # se generan un .tar.gz y un .whl
```

![Carpeta dist con los archivos tar.gz y whl generados](imgs/t5-06-dist.png)

*Figura 3.14 — Archivos `.tar.gz` y `.whl` en `dist/` (numeral 3.14 — 10 pts).*

## 3.15 – 3.16 Instalación del paquete en la carpeta test

```bash
cd ..
cd test
cp ../package-src/dist/model_abandono-0.0.1-py3-none-any.whl .
pip install model_abandono-0.0.1-py3-none-any.whl
```

## 3.17 Verificación de paquetes instalados

```bash
pip freeze
```

![Salida de pip freeze mostrando el paquete model_abandono instalado](imgs/t5-07-pip-freeze.png)

*Figura 3.17 — Paquete del modelo instalado, evidenciado con `pip freeze` (numeral 3.17 — 15 pts).*

## 3.18 Ejecución del script test-package.py

```bash
python3 test-package.py
```

![Salida de la ejecución de test-package.py](imgs/t5-08-test-package.png)

*Figura 3.18 — Ejecución de `test-package.py` (numeral 3.18 — 10 pts).*

## 3.19 – 3.20 Actualización de repositorios

```bash
# En la VM
git add .
git commit -m "Paquete v0.0.1 construido y probado"
git push
```

```bash
# En la máquina local
git pull
```

---

# 4. Modificando el paquete (Parte 4)

## 4.1 Modificación de config.yml

Localmente se modificó el modelo para usar todas las características **excepto una**,
moviendo un elemento de `features` a `temp_features` en `config.yml`.

Característica removida: `<COMPLETAR_FEATURE>`

![Modificación del archivo config.yml moviendo una feature a temp_features](imgs/t5-09-config-yml.png)

*Figura 4.1 — Modificación de `config.yml` (numeral 4.1 — 10 pts).*

## 4.2 – 4.3 Actualización de versión y push

Se actualizó el archivo `VERSION` a `0.0.2`.

```bash
git add .
git commit -m "Modelo con una feature menos; versión 0.0.2"
git push
```

## 4.4 Actualización del repositorio en la VM

```bash
git pull
cat package-src/model/VERSION   # debe mostrar 0.0.2
```

![Archivo VERSION mostrando la versión 0.0.2 en la máquina virtual](imgs/t5-10-version.png)

*Figura 4.4 — Archivo `VERSION` actualizado a `0.0.2` en la VM (numeral 4.4 — 10 pts).*

## 4.5 Repetición del flujo de empaquetamiento (v0.0.2)

```bash
cd package-src
tox run -e train
tox run -e test_package
python3 -m build
cd ..
cd test
cp ../package-src/dist/model_abandono-0.0.2-py3-none-any.whl .
pip install model_abandono-0.0.2-py3-none-any.whl
pip freeze
python3 test-package.py
```

![Instalación (actualización) del paquete model_abandono a la versión 0.0.2](imgs/t5-11-install-002.png)

*Figura 4.5 — Instalación del paquete actualizado a `0.0.2` (numeral 4.5 — 10 pts).*

## 4.6 – 4.7 Push y verificación local

```bash
# En la VM
git add .
git commit -m "Paquete v0.0.2 construido y probado"
git push
```

```bash
# En la máquina local
git pull
ls package-src/dist/   # debe aparecer model_abandono-0.0.2-py3-none-any.whl
```

![Archivo model_abandono-0.0.2-py3-none-any.whl en la máquina local](imgs/t5-12-whl-local.png)

*Figura 4.7 — `model_abandono-0.0.2-py3-none-any.whl` en la máquina local (numeral 4.7 — 5 pts).*

---

## Anexo: resumen de la rúbrica

| Numeral | Evidencia | Puntaje |
|---|---|---|
| 3.1 | Consola AWS EC2 con la máquina en ejecución. | 5 |
| 3.3 | Conexión a la máquina virtual. | 5 |
| 3.12 | Salida de `tox run -e train`. | 10 |
| 3.13 | Salida de `tox run -e test_package`. | 10 |
| 3.14 | Archivos `.tar.gz` y `.whl` en `dist/`. | 10 |
| 3.17 | Paquete del modelo instalado (`pip freeze`). | 15 |
| 3.18 | Ejecución de `test-package.py`. | 10 |
| 4.1 | Modificación de `config.yml`. | 10 |
| 4.4 | Archivo `VERSION` actualizado en la VM. | 10 |
| 4.5 | Instalación del paquete actualizado. | 10 |
| 4.7 | `model_abandono-0.0.2-py3-none-any.whl` en la máquina local. | 5 |
| | **Total** | **100** |
