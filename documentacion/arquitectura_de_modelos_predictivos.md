# Arquitectura de Modelos Predictivos: Fuego y Dispersión de Humo

Este documento especifica el diseño técnico de los dos motores predictivos del sistema: qué variables predicen, qué datos exactos requieren como entrada (alineados a `config.py`) y cuál es su arquitectura interna.

## 1. Visión General: Arquitectura Híbrida Desacoplada

El sistema **no utiliza una única red neuronal para predecir todo**, sino dos modelos especializados acoplados en cascada:

1. **Motor de Propagación del Fuego (Machine Learning / Deep Learning):** Una única red compartida **multi-horizonte** que predice el área afectada acumulada por el frente de llamas a $T+1\text{h}$, $T+3\text{h}$ y $T+6\text{h}$. Se entrena con verdad terreno satelital densa (VIIRS 375 m).

2. **Motor de Dispersión de Humo** $PM_{2.5}$ **(Modelo Físico Numérico + Asimilación):** Toma la energía térmica predicha por el primer modelo y simula el transporte atmosférico mediante ecuaciones diferenciales de advección-difusión, calibrándose con sensores terrestres reales (OpenAQ v3).

> **Justificación técnica:** En una comarca como Bejís existen miles de píxeles satelitales de fuego para entrenar una red neuronal, pero apenas 1 o 2 estaciones físicas de calidad del aire. Usar física atmosférica para el humo evita alucinaciones de la red neuronal en zonas sin sensores.

## 2. Qué Predicen los Modelos (Salidas hacia Routing)

Ambos modelos escriben sus resultados en la tabla `ml_predictions` (`data/outputs/predicciones_ml.parquet`), cumpliendo estrictamente el contrato de `config.py`:

| Columna de Salida | Tipo | Rango / Unidades | Qué significa y cómo lo usa el motor de Rutas (`route_engine.py`) | 
| ----- | ----- | ----- | ----- | 
| **`cell_id`** | `int` | `0 .. N` | Identificador único de la celda de $375 \times 375\text{ m}$ en proyección `EPSG:25830`. | 
| **`horizon_h`** | `int` | `{1, 3, 6}` | Horizonte temporal de la predicción ($T+1\text{h}$, $T+3\text{h}$ o $T+6\text{h}$). | 
| **`prob_fuego`** | `float` | `[0.0, 1.0]` | Probabilidad acumulada de que la celda haya sido alcanzada por el fuego hasta el horizonte `horizon_h`. | 
| **`pm25_pred`** | `float` | $\ge 0.0\ (\mu\text{g/m}^3)$ | Concentración superficial estimada de partículas finas $PM_{2.5}$. Si supera `150.0 µg/m³`, se **penaliza** el tiempo de paso por toxicidad y baja visibilidad. | 

### Gestión de Umbrales y Acciones Operativas por Horizonte

En lugar de distorsionar la función de pérdida durante el entrenamiento (lo que descalibraría las probabilidades que alimentan el modelo físico de humo), el sistema mantiene **probabilidades bien calibradas** y diferencia la **contundencia de la acción operativa** en el motor de rutas según el horizonte:

| Horizonte | Umbral de Activación | Sensibilidad | Acción Operativa en Routing y Despacho |
| :--- | :--- | :--- | :--- |
| **$T+1\text{h}$ (Emergencia Inmediata)** | **Bajo ($p > 0.25$)** | **Muy alta** (Prioriza *Recall*) | **Corte total de carretera (`peso = inf`)** para todo el tráfico. El coste de una falsa alarma es un desvío; el de un fallo es atrapar vehículos en llamas. |
| **$T+3\text{h}$ (Ventana Logística)** | **Medio ($p > 0.30$)** | **Alta** | **Orden de pre-evacuación de centros vulnerables** (hospitales, residencias, colegios) y penalización suave de ruta, sin cortar aún autovías principales. |
| **$T+6\text{h}$ (Planificación Táctica)** | **Exploratorio ($p > 0.20$)** | **Cono de incertidumbre** | **No altera rutas civiles** (alta incertidumbre meteorológica a 6h). Sirve para **posicionar medios aéreos** y brigadas en los flancos críticos. |

## 3. Qué Necesitan los Modelos (Variables de Entrada)

Todos los datos de entrada deben llegar proyectados sobre la rejilla maestra (`grid_base.parquet`) en pasos temporales regulares.

### A. Variables Estáticas del Terreno (Desde Captura B)

* `slope_deg` (`float`): Pendiente media de la celda en grados (Copernicus DEM 30 m). El fuego duplica aproximadamente su velocidad cada 10° de pendiente ascendente.

* `ndmi_base` (`float`): Índice de humedad de la vegetación previo al incendio (Sentinel-2 L2A). Valores cercanos a `-0.25` indican combustible muy seco.

### B. Variables Dinámicas en Tiempo Real / Replay (Desde Captura A)

* `active_fire` (`int`): Máscara binaria (`0` o `1`) de focos activos detectados por satélites VIIRS (`NOAA-20` / `NOAA-21`).

* `frp` (`float`): *Fire Radiative Power* en megavatios (MW); mide la intensidad térmica del foco.

* `wind_u`, `wind_v` (`float`): Componentes vectoriales del viento a 80 m de altura ($\text{m/s}$) extraídas de Open-Meteo.

* `wind_gusts` (`float`): Rachas máximas a 10 m ($\text{m/s}$); determinan el salto de pavesas y la turbulencia.

* `vpd` / humedad relativa (`float`): Déficit de presión de vapor calculado a partir de `temperature_2m` y `dewpoint_2m`.

* `pm25_surface` (`float`): Mediciones reales de estaciones terrestres OpenAQ v3 (usadas para calibrar el modelo físico de humo).

### C. Variables Derivadas (*Feature Engineering* Espacial)

Calculadas internamente por el módulo de ML antes de inferir:

* **Vecindario** $3 \times 3$ **(*Spatial Lags*):** Número de celdas adyacentes ardiendo (`neighbors_burning`) y `FRP` máxima en el entorno inmediato (`max_frp_3x3`).

* **Alineamiento Viento–Pendiente:** Producto escalar entre el vector viento $(u, v)$ y el gradiente de elevación ascendente. Captura el efecto chimenea en barrancos y laderas.

## 4. Estructura del Modelo 1: Propagación del Fuego

Para garantizar que el sistema funcione desde la fase inicial y escale después a aprendizaje profundo, el módulo implementa dos niveles compatibles con la misma entrada y salida:

### Nivel 1: Modelo Baseline Tabular (`LightGBM`)

* **Entrada:** Fila por `(cell_id, timestamp)` con las variables físicas de la celda y sus agregados de vecindad $3 \times 3$.

* **Configuración:** Tres clasificadores binarios ligeros (`lgbm_1h`, `lgbm_3h`, `lgbm_6h`) con ajuste de desbalanceo (`scale_pos_weight`) porque más del 97 % de las celdas no arden.

* **Validación:** División estrictamente temporal (ej. 15–17 de agosto para entrenar, 18–20 de agosto para validar), nunca aleatoria.

### Nivel 2: Modelo Avanzado Multi-Horizonte (`U-Net + ConvLSTM` en PyTorch)

En lugar de entrenar tres redes separadas (lo que triplicaría el riesgo de sobreajuste y generaría contradicciones físicas entre horizontes), se utiliza **una única red neuronal compartida** que se bifurca únicamente en los 3 canales de salida.

La rejilla tabular se reorganiza en una matriz 2D de $80 \times 80$ celdas ($30 \times 30\text{ km}$). Se apilan $T = 4$ instantes pasados ($t-3\text{h}$ a $t$) con $C = 8$ canales físicos:

$$
\text{Tensor de entrada } X \in \mathbb{R}^{B \times 4 \times 8 \times 80 \times 80}
$$

```
Entrada (B, 4, 8, 80, 80)
   │
   ▼  [Encoder Espacial 2D — Extrae patrones locales por instante]
Conv2d(8→32)  + BN + ReLU + MaxPool(2) ──► Skip 1 (40x40)
Conv2d(32→64) + BN + ReLU + MaxPool(2) ──► Skip 2 (20x20)
Conv2d(64→128)+ BN + ReLU + MaxPool(2) ──► Cuello de botella (B, 4, 128, 10, 10)
   │
   ▼  [Bottleneck Temporal — Aprende la dinámica de avance en el tiempo]
ConvLSTM2d(in=128, hidden=128, kernel=3x3) ──► Estado oculto final (B, 128, 10, 10)
   │
   ▼  [Decoder Espacial — Reconstruye la resolución de 375m con Skip Connections]
UpConv(128→64) + Concat(Skip 2) + Conv2d ──► (B, 64, 20, 20)
UpConv(64→32)  + Concat(Skip 1) + Conv2d ──► (B, 32, 40, 40)
UpConv(32→16)  + Conv2d                  ──► (B, 16, 80, 80)
   │
   ▼  [Cabezal Monótono Multi-Horizonte]
Conv2d(16 → 3, kernel=1x1) ──► Logits (z_1, z_3, z_6) ──► Y_hat (B, 3, 80, 80) [T+1h, T+3h, T+6h]
```

#### Garantía Matemática de Monotonía Temporal ($P_{6\text{h}} \ge P_{3\text{h}} \ge P_{1\text{h}}$)

Para el enrutamiento de emergencias, la red predice **área afectada acumulada** (*"¿habrá sido alcanzada esta celda por el fuego en algún momento $\le t$?"*) y no frente activo instantáneo. Si predijera llama viva instantánea, una carretera quemada a la hora 1 aparecería con cenizas frías a la hora 6 ($P_{1\text{h}} = 0.88 \rightarrow P_{6\text{h}} = 0.05$), provocando una **falsa reapertura** de una vía destruida.

Al tratarse de sucesos acumulados anidados ($A_{1\text{h}} \subseteq A_{3\text{h}} \subseteq A_{6\text{h}}$), la probabilidad nunca puede disminuir al ampliar el horizonte temporal:

$$
0 \le P_{1\text{h}} \le P_{3\text{h}} \le P_{6\text{h}} \le 1
$$

Para garantizar esta propiedad por arquitectura sin romper la retropropagación de gradientes, la capa final transforma los tres valores brutos $(z_1, z_3, z_6)$ mediante incrementos residuales positivos sobre el margen restante $(1 - P)$:

$$
P_{1\text{h}} = \sigma(z_1)
$$

$$
P_{3\text{h}} = P_{1\text{h}} + (1 - P_{1\text{h}}) \cdot \sigma(z_3)
$$

$$
P_{6\text{h}} = P_{3\text{h}} + (1 - P_{3\text{h}}) \cdot \sigma(z_6)
$$

#### Función de Pérdida Conjunta ($\text{BCE} + \text{Dice Loss}$)

Dado el fuerte desbalanceo espacial (> 97 % de celdas sin fuego), la red se entrena sumando el error de los tres horizontes mediante una combinación de Entropía Cruzada Binaria ponderada y *Dice Loss*:

$$
\mathcal{L}_h(Y_h, \hat{Y}_h) = 0.5 \cdot \text{BCE}_{\text{pos\_weight}}(Y_h, \hat{Y}_h) + 0.5 \cdot \left(1 - \frac{2 \sum Y_h \hat{Y}_h + \epsilon}{\sum Y_h + \sum \hat{Y}_h + \epsilon}\right)
$$

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{1\text{h}} + \mathcal{L}_{3\text{h}} + \mathcal{L}_{6\text{h}}
$$

## 5. Estructura del Modelo 2: Dispersión Física del Humo ($PM_{2.5}$)

El campo superficial de humo $C(x, y, t)$ en $\mu\text{g/m}^3$ se resuelve mediante integración numérica en NumPy sobre la misma matriz de $80 \times 80$ celdas en tres pasos:

### Paso 1: Cálculo de Emisión desde la Predicción de Fuego ($Q$)

A partir de la probabilidad de fuego predicha $P_{\text{fuego}}$ y la potencia radiativa media $\overline{\text{FRP}}$, se estima la tasa de emisión de partículas finas ($\mu\text{g/s}$):

$$
Q(x, y, t) = \big(P_{\text{fuego}}(x, y, t) \cdot \overline{\text{FRP}}\big) \cdot \beta \cdot \text{EF}_{PM_{2.5}} \cdot 10^6
$$

*(donde* $\beta \approx 0.368\ \text{kg MJ}^{-1}$ *es el factor de combustión de biomasa y* $\text{EF}_{PM_{2.5}} \approx 17.5\ \text{g kg}^{-1}$ *es el factor de emisión en matorral/pinar mediterráneo).*

### Paso 2: Ecuación de Advección-Difusión 2D

El transporte del humo se rige por el arrastre del viento $(u, v)$, la turbulencia atmosférica ($K_h$), la dilución en la altura de mezcla ($H_{\text{mix}}$) y la deposición ($\lambda_{\text{dep}}$):

$$
\frac{\partial C}{\partial t} + u \frac{\partial C}{\partial x} + v \frac{\partial C}{\partial y} = K_h \left(\frac{\partial^2 C}{\partial x^2} + \frac{\partial^2 C}{\partial y^2}\right) + \frac{Q(x, y, t)}{H_{\text{mix}} \cdot \Delta x^2} - \lambda_{\text{dep}} C
$$

* **Discretización:** Se resuelve con diferencias finitas explícitas usando esquema **Upwind** (mira siempre en dirección contraria al viento) y paso de integración interno $\Delta t \le \frac{\Delta x}{\vert{}u\vert{}_{\max} + \vert{}v\vert{}_{\max}}$ (condición de estabilidad CFL, $\Delta t \approx 20\text{ s}$).

### Paso 3: Calibración con Sensores Reales (OpenAQ v3)

Cuando existen lecturas terrestres reales $C_{\text{OpenAQ}}$ en celdas de estaciones cercanas, se calcula un factor multiplicativo acotado $\gamma \in [0.3, 3.0]$ para ajustar toda la pluma simulada a la realidad medida a ras de suelo:

$$
C_{\text{calibrado}}(x, y, t) = \gamma \cdot C_{\text{sim}}(x, y, t)
$$