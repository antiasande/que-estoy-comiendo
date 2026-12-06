# ¿Qué estoy comiendo?

**Clasificación de platos con descriptores clásicos, CLIP y FAISS sobre Food-101**

Proyecto 6 · Algoritmos y Arquitecturas para Procesado de Imágenes · Curso 2026–2027

Álvaro Herrero Vidal y Antía Sande Fernández

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/antiasande/que-estoy-comiendo/blob/main/proyecto_final_AAPI.ipynb)

---

## El reto

¿Distingue una máquina la paella del risotto, y el postre del plato principal? ¿Qué platos confunde, y los confundiría también un camarero?

## La solución

Elegimos 10 platos de Food-101 que forman pares a priori difíciles y que permiten estudiar la separación entre dulce y salado:

| Salados | Dulces |
|---|---|
| paella, risotto, pizza, sushi, hamburguesa, ensalada César | churros, tiramisú, helado, tarta de chocolate |

Sobre ellos construimos un sistema en cuatro bloques:

1. **Extracción de características.** Tres descriptores clásicos (momentos de color en Lab, histograma de color HSV y textura LBP) y dos embeddings de redes preentrenadas (ResNet-50 y CLIP ViT-B/32).
2. **Anotación semántica.** Etiquetado zero-shot con CLIP, comparando seis versiones de prompts y analizando cinco fallos.
3. **Índice.** Clasificación kNN con FAISS y comparación del tiempo de consulta frente a la búsqueda exhaustiva y frente a índices aproximados (IVF y HNSW).
4. **Reto.** Comparamos los errores de la máquina con nuestra propia anotación (dulce o salado, y qué postre es) y medimos el acuerdo con la κ de Cohen.

## Pipeline

```
Food-101 (101 platos, 101.000 imágenes)
  │
  ├─ Selección de 10 platos con la partición oficial train/test       10.000 imágenes
  ├─ EDA inicial: tamaños, balance, archivos corruptos
  ├─ Eliminación de duplicados con dHash                               9 imágenes eliminadas
  ├─ Muestreo de 200 imágenes por plato (150 train / 50 test)         2.000 imágenes
  │
  ├─ Características: Lab, HSV, LBP, ResNet-50, CLIP
  ├─ CLIP zero-shot con 6 versiones de prompts
  ├─ kNN con índice FAISS · tiempos frente a búsqueda exhaustiva
  ├─ Intervalos de confianza del F1 (bootstrap)
  │
  └─ Análisis de errores y comparación con anotación humana
```

## Resultados

### Clasificación de los 10 platos

F1 macro sobre las 500 imágenes de test (el azar daría 0,10):

| Características | kNN con FAISS | Regresión logística |
|---|---:|---:|
| Momentos de color Lab | 0,331 | 0,320 |
| Histograma HSV | 0,328 | 0,246 |
| LBP | 0,260 | 0,382 |
| Lab + LBP | 0,345 | 0,492 |
| Lab + HSV + LBP | 0,325 | 0,444 |
| ResNet-50 | 0,843 | 0,866 |
| CLIP | 0,939 | 0,949 |
| **CLIP zero-shot (sin entrenamiento)** | **0,972** | — |

Gana CLIP: se entrenó con pares imagen–texto y ha aprendido conceptos de comida, no solo colores y texturas. Entre los descriptores clásicos no hay diferencias significativas con kNN.

### Anotación semántica con CLIP

| Prompt | F1 macro (test) |
|---|---:|
| «paella» | 0,957 |
| «a photo of paella.» | 0,964 |
| «a photo of paella, a type of food.» | **0,972** |
| Descripción visual del plato | 0,958 |
| «una foto de paella, un tipo de comida.» | 0,941 |
| Media de tres versiones | 0,964 |

### Índice FAISS

| | Tiempo por consulta |
|---|---|
| Base de 1.500 imágenes | menos de 1 ms con cualquier método |
| Índices aproximados (IVF, HNSW) frente a búsqueda exhaustiva | entre 2 y 16 veces más rápidos, perdiendo como mucho 0,02 de F1 |
| Base sintética de 100.000 vectores | IVF y HNSW, entre 50 y 80 veces más rápidos |

### Respuesta al reto

| | Personas | CLIP zero-shot | ResNet-50 |
|---|---:|---:|---:|
| Dulce o salado (100 fotos) | 100 %, κ = 1 entre anotadores | 98 % | — |
| Qué postre es (40 fotos difíciles) | 82,5 % y 95 %, κ = 0,826 | 82,5 % | 50 % |

- La máquina casi solo confunde **tiramisú y tarta de chocolate**; paella y risotto apenas se confunden.
- Separar dulce de salado es trivial para personas y para CLIP; distinguir qué postre es nos cuesta también a nosotros.
- Todas las fotos en las que alguno de nosotros falla o duda las falla también al menos un modelo: la máquina se equivoca donde también se equivocaría un camarero mirando solo la foto. CLIP lo hace al nivel de una persona; ResNet-50 falla además fotos que para nosotros eran claras.

## Dataset

- **Fuente:** Food-101. L. Bossard, M. Guillaumin y L. Van Gool, *Food-101 – Mining Discriminative Components with Random Forests*, ECCV 2014. [Página oficial](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/).
- **Subconjunto usado:** los 10 platos con sus 1.000 imágenes cada uno, la partición oficial train/test y nuestros CSV de anotación.
- **Descarga:** [food10_completo.zip](https://upm365-my.sharepoint.com/:u:/g/personal/antia_sande_alumnos_upm_es/IQDIYKBf7sQ2SJLXvNfVpm3yAR_8Dz0qcOTitRz_6GlgbRE?e=haPYss) (OneDrive, 485 MB). El cuaderno lo descarga y descomprime automáticamente.
- Las imágenes se usan únicamente con fines académicos, conforme a los términos de la fuente original.

## Cómo reproducir los resultados

1. Abrir el cuaderno con el botón *Open in Colab*.
2. Activar la GPU: *Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU*.
3. *Entorno de ejecución → Ejecutar todas*.

La primera celda descarga los datos de OneDrive, así que no hace falta ningún paso manual. La ejecución completa tarda unos [15 minutos] minutos con GPU T4. Las semillas son fijas, por lo que la selección de imágenes y los resultados coinciden con los del cuaderno guardado; solo los tiempos de consulta varían ligeramente entre ejecuciones.

## Presentación y demo

- **Diapositivas:** [presentacion.pdf](presentacion.pdf)
- **Vídeo de la demo:** [ver vídeo]([https://upm365-my.sharepoint.com/:v:/g/personal/antia_sande_alumnos_upm_es/IQDo_AlJ-D7vT59tBbQSZ6S8AfvSaiNM7JL7DcGBuboysr0?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=q4KSlQ](https://upm365-my.sharepoint.com/:v:/g/personal/antia_sande_alumnos_upm_es/IQDo_AlJ-D7vT59tBbQSZ6S8AZm-tW5C_NLIBVm5puQxtck?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=V4Zax1))

## Contenido del repositorio

| Fichero | Descripción |
|---|---|
| `proyecto_final_AAPI.ipynb` | Cuaderno principal, ejecutado de principio a fin y guardado con las salidas |
| `preparar_zip_onedrive.ipynb` | Cuaderno auxiliar con el que generamos el zip de OneDrive |
| `requirements.txt` | Librerías utilizadas |
| `presentacion.pdf` | Diapositivas de la presentación |
