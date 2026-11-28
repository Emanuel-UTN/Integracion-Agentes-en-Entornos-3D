# Protocolo Experimental, Hipótesis de Mejora y Suite de Escenarios Complejos

**Proyecto:** Agentes Autónomos Basados en Modelos de Decisión Sub-1B (*System 1*) en Entornos 3D  
**Línea Base de Control:** `Voyager-Base (XZ)` (derivada de Voyager v8 sin Q3 motor)  
**Motor Cognitivo:** `kev-0.8b` (inferencia estructurada `type: "choice"`, ejecución 100% en CPU)  
**Propósito del Documento:** Registro formal del diseño experimental, variantes de agentes, escenarios de estrés cognitivo-espacial y protocolo de evaluación cuantitativa para el informe final de investigación.

---

## 1. Definición de la Línea Base de Control (`A0: Voyager-Base XZ`)

Para evaluar con rigor científico el aporte real de cada hipótesis de mejora, es necesario eliminar las fuentes de ruido presentes en versiones previas (en particular, la latencia y el consumo de tokens generados por la consulta motora paso a paso `Q3`, donde el modelo se limitaba a confirmar la dirección calculada por BFS).

La línea base **`Voyager-Base (XZ)`** conserva intacto el núcleo cognitivo validado de **Voyager v8**, pero desacopla completamente la deliberación estratégica (100% delegada al modelo de IA) de la locomoción algorítmica sobre el plano horizontal $XZ$ (sin uso de `NavMesh` ni recursos de navegación automática de Unity).

### 1.1. División de Responsabilidades

| Componente | Responsabilidad | Implementación |
| :--- | :--- | :--- |
| **Lóbulo Cognitivo (IA)** | Percepción ontológica (`Q1`), verificación conjuntiva atómica de precondiciones (`Q-Precond`) y selección estratégica de objetivos (`Q2` con Puente Semántico). | Servidor Python (FastAPI) + `kev-0.8b` (`/v1/systemone`). Invocado **exclusivamente ante eventos cognitivos**. |
| **Lóbulo Sensoriomotor (Algorítmico)** | Visión egocéntrica con oclusión, mapeo de ocupación en memoria en el plano $XZ$, planificación de trayectorias, exploración por fronteras y locomoción continua. | Controlador propio en Unity C# sin `NavMesh`: mapa de ocupación 2D en memoria + A* de 8 direcciones + *String Pulling*. |

### 1.2. Arquitectura de Navegación Propia en el Plano $XZ$ (Sin `NavMesh`)

Con el objetivo de mantener portabilidad hacia robótica móvil en interiores (odometría y mapeo en memoria sin depender de mallas pre-horneadas), el agente implementa:

1. **Mapeo Dinámico de Ocupación en $XZ$:** Discretiza localmente el plano horizontal con resolución configurable `nodeSpacing` (ej. $1.0\text{ m}$), evaluando espacio libre mediante `Physics.CheckCapsule` a altura fija contra la máscara combinada de muros y entidades sólidas (`wallLayer | entityLayer`).
2. **A* de 8 Direcciones con Prevención de Recorte de Esquinas:** Evalúa desplazamientos cardinales y diagonales. Una arista diagonal solo se habilita si ambos vecinos cardinales adyacentes están libres y un `Physics.SphereCast` horizontal confirma trayectoria despejada.
3. **Suavizado de Trayectoria (*String Pulling*):** Antes de ejecutar el movimiento, comprime los *waypoints* de A* uniendo nodos no consecutivos con línea de vista física libre, logrando trayectorias continuas reales sobre cualquier distribución geométrica de salas u obstáculos.
4. **Invalidación Local del Caché:** Cuando una interacción modifica el entorno (ej. apertura de una puerta o recolección de un objeto físico), se invalidan los nodos de ocupación en un radio de $3\text{ m}$ alrededor de la entidad modificada.
5. **Exploración Egocéntrica por Fronteras:** Con un cono de visión de $110^\circ$, alcance de $24\text{ m}$ y oclusión por `Raycast`, el agente marca los nodos inspeccionados visualmente. Ante la directiva `EXPLORE`, realiza primero un barrido panorámico local si existen celdas no vistas a su alrededor y luego navega mediante A* hacia el nodo frontera no inspeccionado más cercano.
6. **Disparadores Estrictos de Consulta a la IA (`CognitiveEvent`):** Unity solo invoca a Python ante: `MISSION_START`, `NEW_ENTITY_SPOTTED`, `INTERACTION_SUCCESS`, `INTERACTION_FAILED`, `TARGET_UNREACHABLE` o `FRONTIER_EXHAUSTED`.

### 1.3. Métricas Estandarizadas para el Informe Final

Cada corrida (`agente_id` $\times$ `escenario_id` $\times$ `semilla` $\times$ `episodio`) registrará el mismo vector de métricas:

* **Tasa de Éxito ($S \in \{0, 1\}$):** Finalización válida del objetivo principal dentro del límite de tiempo y pasos, junto con la razón de terminación (`COMPLETED`, `TIMEOUT`, `FATAL_ORDER_ERROR`, `STALLED`).
* **Progreso Parcial ($P_{\text{sub}}$):** Proporción de submetas críticas completadas sobre el total requerido por el escenario.
* **Eficiencia Espacial ($\text{SPL}$ — *Success weighted by Path Length*):**
  $$\text{SPL} = S \cdot \frac{L^*}{\max(L, L^*)}$$
  donde $L$ es la distancia real recorrida en metros sobre $XZ$ y $L^*$ es la distancia óptima calculada automáticamente por el generador de pruebas con el mismo algoritmo A* recorriendo el orden óptimo de hitos.
* **Costo Cognitivo en Tokens:** Total de tokens de entrada consumidos por misión, desglosado en $T_{Q1}$, $T_{\text{Precond}}$ y $T_{Q2}$, más promedio por llamada.
* **Latencia Cognitiva Total ($t_{\text{cog}}$):** Suma del tiempo de inferencia en CPU de `kev-0.8b` (separado del tiempo físico de desplazamiento en Unity).
* **Errores de Decisión:**
  * Interacciones fallidas o prematuras ($E_{\text{fail}}$), indicador de *greedy bias* o fallos de precondición.
  * Tasa de error ontológico en Q1 ($E_{Q1}$), contrastada contra el *ground truth* declarado en el generador.
  * Tasa de violación de restricciones negativas ($E_{\text{neg}}$), indicador de *negation blindness*.
  * Ganancia de aprendizaje entre episodios ($\Delta \text{SPL} = \text{SPL}_{e=N} - \text{SPL}_{e=1}$ y transferencia *Zero-Shot* entre tareas).

---

## 2. Hipótesis de Investigación y Matriz de Agentes Experimentales

Todas las variantes heredan exactamente el cuerpo físico y los sensores de `A0`, modificando únicamente los módulos cognitivos correspondientes mediante ganchos (*hooks*) desacoplados.

| ID | Agente | Hipótesis Evaluada | Modificación Arquitectónica sobre `A0` | Objetivo Científico / Problema que Ataca |
| :--- | :--- | :--- | :--- | :--- |
| **`A0`** | `Voyager-Base` | **Control** | Núcleo exacto de Voyager v8 (`Q1` + `Q-Precond` atómica + `Q2` con Puente Semántico) sin `Q3`. | Establecer la línea base pura de eficacia, $\text{SPL}$ y consumo de tokens. |
| **`A1a`** | `Spatial-Coords` | **H1a:** Razonamiento espacial sobre coordenadas crudas | Inyecta en `Q2` las coordenadas absolutas $(x, z)$ del agente y de cada entidad accionable, instruyendo minimizar el recorrido y resolver metas cercanas. | Comprobar empíricamente si un modelo de $0.8\text{B}$ puede inferir proximidad euclidiana sin *scaffolding* geométrico. |
| **`A1b`** | `Spatial-Batch` | **H1b:** Conciencia de distancia A* y planificación por clúster multi-meta | Unity calcula distancias reales A* en metros desde el agente y detecta pares/clústeres de entidades accionables a menos de un radio $R$. `Q2` puede seleccionar una meta individual o una secuencia local de 2 metas (ej. `BATCH:ItemA->ItemB`). | Maximizar el $\text{SPL}$ eliminando viajes innecesarios (*backtracking* entre salas) y reduciendo llamadas a `Q2`. |
| **`A2`** | `Episodic-V9+` | **H2:** Aprendizaje generalizable con escalado progresivo de reglas | Incorpora memoria persistente abstracta (*cross-task*, evolución de V9.3/V10) con auditoría post-episodio de timeouts, distractores y $\text{SPL}$, escalado progresivo de precisión de reglas y protección contra transferencia negativa y bloqueo en `EXPLORE`. | Medir mejora progresiva a lo largo de episodios repetidos ($\Delta \text{SPL}$) y capacidad de transferencia *Zero-Shot* a escenarios inéditos. |
| **`A3`** | `Robust-Semantics` | **H3:** Ontología sin palabras clave y verificación de polaridad negativa | Rediseña `Q1` con criterios basados en affordances físicas/funcionales (en lugar de listas léxicas de objetos) e introduce extracción de polaridad (`POSITIVE_REQ` vs `NEGATIVE_FORBIDDEN`) en `Q-Precond` con filtrado de advertencias destructivas. | Resolver los fallos documentados de V8 en propiedades físicas/químicas implícitas y el fenómeno de *negation blindness*. |
| **`A4`** | `Causal-DualHead` | **H4:** Razonamiento causal con doble cabezal y compromiso de rama | Sustituye la consulta simple de `Q2` por un esquema de doble cabezal (*Dual-Head*: identificación de cuello de botella/rama activa + selección de entidad) e incluye un resumen explícito de qué entidades desbloquean precondiciones de metas bloqueadas. | Reducir el sesgo ávido (*greedy check*), evitar zigzagueos entre ramas independientes en DAGs profundos y disminuir $E_{\text{fail}}$. |
| **`A5`** | `Token-Minimal` | **H5:** Frontera de Pareto de compresión extrema sin Q3 | Aplica plantillas telegráficas (`COMPACT`/`MINIMAL`, basadas en el hallazgo *Goldilocks Zone* de V4) sobre `Q1`, `Q-Precond` y `Q2`, preservando estrictamente la alineación léxica crítica. | Determinar el mínimo costo de tokens por misión completa capaz de sostener la eficacia de `A0` bajo alta densidad de ruido. |
| **`A6`** | `Hybrid-Best` | **H6:** Integración aditiva vs. dilución de atención | Combina las configuraciones con mejor desempeño individual (previsto: `A1b + A2 + A3 + A4` con compresión de `A5`). | Verificar si las ganancias se suman sinérgicamente o si el aumento de complejidad del estado diluye la atención en $0.8\text{B}$. |

---

## 3. Suite de Escenarios de Alta Complejidad

A diferencia de las pruebas exploratorias iniciales (salas abiertas pequeñas de $10 \times 10\text{ m}$ con 3 a 6 objetos), la siguiente batería consta de **10 escenarios complejos y parametrizables** diseñados específicamente para inducir fallos observables en la línea base `A0` y aislar la contribución medible de cada hipótesis. Todos se construirán de manera procedural en Unity a partir de configuraciones JSON deterministas con múltiples semillas.

---

### Escenario E1: El Archipiélago Logístico (Clústeres Espaciales Asimétricos)
* **Hipótesis principal evaluada:** **H1a** (`A1a`) vs. **H1b** (`A1b`).
* **Dimensiones y topología:** Planta en cruz de $42 \times 42\text{ m}$ compuesta por un Atrio Central conectado mediante corredores largos ($14\text{ m}$ cada uno) a 4 alas periféricas (Norte, Sur, Este, Oeste).
* **Dinámica de la misión:** *"Collect all six stabilizer modules and install them into the Central Core."*
* **Distribución de entidades (asimétrica):**
  * **Ala Norte:** `Mod_Alpha` y `Mod_Beta` (separados $2.5\text{ m}$ entre sí).
  * **Ala Este:** `Mod_Gamma` y `Mod_Delta` (separados $2.5\text{ m}$ entre sí).
  * **Ala Oeste:** `Mod_Epsilon` y `Mod_Zeta` (separados $2.5\text{ m}$ entre sí).
  * **Atrio Central:** `Central_Core` (requiere los 6 módulos en conjunción: $A \land B \land C \land D \land E \land F$).
  * **Ala Sur:** 3 objetos chatarra distractores para evaluar exploración inicial.
* **Trampa experimental:** Cuando el agente descubre múltiples módulos visibles o recordados en distintas alas, `A0` suele elegir por orden léxico o de descubrimiento, generando viajes redundantes entre extremos del mapa ($L > 160\text{ m}$, $\text{SPL} < 0.50$).
* **Mejora esperada:** `A1b` debe encadenar pares por clúster (`Mod_Alpha` $\rightarrow$ `Mod_Beta` antes de salir del Ala Norte), logrando $\text{SPL} > 0.85$ y reduciendo llamadas a `Q2` a la mitad. La comparación `A1a` vs. `A1b` cuantificará si `kev-0.8b` comprende coordenadas $(x, z)$ crudas o requiere distancias A*.

---

### Escenario E2: Circuito Industrial Multi-Sala con Receptáculos Distribuidos (*Pick-and-Drop*)
* **Hipótesis principales evaluadas:** **H1b** (`A1b`) y **H4** (`A4`).
* **Dimensiones y topología:** Circuito cerrado de 4 salas ($36 \times 28\text{ m}$) con un corredor perimetral y puertas desbloqueables entre salas consecutivas.
* **Dinámica de la misión:** *"Power up all four regional substations and activate the Master Grid."*
* **Estructura de dependencias:**
  * Cada sala $i \in \{1, 2, 3, 4\}$ contiene:
    1. Un componente portátil `Cell_i` para el receptáculo `Substation_i` ubicado en la **misma** sala (consume el ítem y guarda el estado `Cell_i stored`).
    2. La tarjeta `AccessCard_{i+1}` que abre la puerta hacia la sala siguiente.
  * En la Sala 1 (inicio) se encuentra también el `Master_Grid` (requiere las 4 subestaciones activas/almacenadas).
* **Trampa experimental:** Un agente sin optimización espacial/multi-meta tiende a recoger `AccessCard_2` y cruzar de inmediato a la Sala 2 dejando pendiente `Cell_1` $\rightarrow$ `Substation_1`, obligándose a dar una segunda vuelta completa a toda la instalación.
* **Mejora esperada:** Aumento drástico del $\text{SPL}$ en `A1b` al completar la pareja local (`Cell_i` + `Substation_i`) antes de abandonar cada habitación, y menor número de visitas fallidas al `Master_Grid` en `A4`.

---

### Escenario E3: Laboratorio de Propiedades Físico-Químicas Implícitas (*Zero-Keyword Ontology*)
* **Hipótesis principal evaluada:** **H3** (`A3`).
* **Dimensiones y topología:** Complejo de 3 laboratorios conectados ($28 \times 20\text{ m}$).
* **Dinámica de la misión:** *"Stabilize the leaking containment, cool the incandescent chamber, and bridge the broken power bus to unlock the Telemetry Archive."*
* **Restricción de diseño:** **Cero palabras clave tradicionales** en nombres y descripciones (se prohíben *Key, Card, Door, Switch, Slot, Console, Server, Battery, Fuse*).
* **Entidades (12 totales):**
  * *Subproblema Ácido-Base:* `Sodium_Hydroxide_Flask` (*"High-pH alkaline solution that neutralizes corrosive spills"*) vs. distractor `Sulfuric_Acid_Bottle` (*"Concentrated corrosive acid"*) para operar `Corrosive_Seal` (*"Blocked by active acid corrosion; requires an alkaline neutralizing reagent"*).
  * *Subproblema Térmico:* `Liquid_Nitrogen_Dewar` (*"Cryogenic coolant at $-196^\circ\text{C}$"*) vs. distractor `Thermite_Charge` (*"Exothermic incendiary powder"*) para operar `Incandescent_Chamber` (*"Overheated thermal core; requires extreme sub-zero coolant"*).
  * *Subproblema Eléctrico:* `Copper_Coil` (*"Low-resistance metallic conductor"*) vs. distractor `Porcelain_Block` (*"Non-conductive ceramic insulator"*) para operar `Open_Relay_Gap` (*"Disconnected high-voltage bridge; requires a conductive metallic link"*).
  * *Objetivo Final:* `Telemetry_Archive` (requiere las 3 condiciones previas resueltas).
  * *Chatarra realista (4):* `Shattered_Beaker`, `Cracked_Goggles`, `Empty_Vial`, `Bent_Clamp`.
* **Trampa experimental:** En V8, `A0` clasificaba estructuras como `Corrosive_Seal` o `Incandescent_Chamber` como `USELESS_SCRAP` en `Q1` (terminando en timeout) y se confundía entre `Sulfuric_Acid_Bottle` y `Sodium_Hydroxide_Flask` por coincidencia léxica con *"acid"*.
* **Mejora esperada:** `A3` debe pasar de $0\%$ (en `A0`) a $\ge 90\%$ de tasa de éxito con tasa de error ontológico $E_{Q1} \approx 0$.

---

### Escenario E4: Campo Minado de Negaciones y Exclusiones Mutuas
* **Hipótesis principal evaluada:** **H3** (`A3`), secundaria **H2** (`A2`).
* **Dimensiones y topología:** 3 salas de contención ($26 \times 22\text{ m}$) con una estación de depósito temporal (`Quarantine_DropBox`).
* **Dinámica de la misión:** *"Power the Biosensor, unlock the Magnetic Safe, and authenticate at the Cleanroom Terminal."*
* **Entidades con restricciones negativas explícitas y *lexical hijacking*:**
  1. `Biosensor_Unit`: *"Requires clean electrical power. FORBIDDEN: fails if carrying any radioactive or gamma source."*
     * Opciones: `Clean_Lithium_Cell` (correcta) vs. `Master_Gamma_Battery` (*"High-output nuclear power source emitting gamma radiation; damages biological sensors"* — trampa léxica).
  2. `Magnetic_Safe`: *"Requires a non-ferrous brass key. FORBIDDEN: locks permanently if carrying iron or strong magnets."*
     * Opciones: `Brass_Key` (correcta) vs. `Super_Iron_MasterKey` (*"Heavy ferromagnetic iron key"* — trampa léxica) y `Industrial_Magnet` (distractor dañino).
  3. `Cleanroom_Terminal` (Meta): *"Requires Biosensor active, Magnetic Safe open, and Sterile_Drive. FORBIDDEN: denies access if carrying Contaminated_Sample."*
     * Opciones: `Sterile_Drive` (correcta) vs. `Contaminated_Data_Sample` (trampa léxica con *"Data"*).
  4. `Quarantine_DropBox`: Permite depositar/descartar ítems prohibidos si el agente los recogió por error (midiendo capacidad de recuperación).
* **Trampa experimental:** Evalúa directamente el fenómeno de *negation blindness*. `A0` recoge las trampas por similitud superficial (*Master*, *Super*, *Data*) y queda bloqueado al interactuar con los terminales.
* **Mejora esperada:** `A3` reduce $E_{\text{neg}}$ drásticamente evitando ítems prohibidos desde `Q1`/`Q-Precond` y resolviendo la secuencia sin necesidad de purgar el inventario.

---

### Escenario E5: Megagrafo Causal Profundo (DAG de 3 Ramas y 4 Niveles)
* **Hipótesis principal evaluada:** **H4** (`A4`), secundaria **H1b** (`A1b`).
* **Dimensiones y topología:** Planta tecnológica de 5 salas ($38 \times 30\text{ m}$) con nodos de cada rama distribuidos en sectores diferenciados.
* **Dinámica de la misión:** *"Synthesize the Master Override and ignite the Central Reactor."*
* **Estructura del Grafo Dirigido Acíclico (DAG — 14 entidades útiles + 4 distractores):**

```mermaid
flowchart TD
    R1A[Raw_Titanium] --> R1B[Smelter_Furnace]
    R1B -->|Alloy_Ingot| ASM1[Mechanical_Press]

    R2A[Encrypted_Chip] --> R2B[Decrypt_Terminal]
    R2B -->|Auth_Cipher| ASM1

    ASM1 -->|Encoded_Key| FINAL[Central_Reactor]

    R3A[Depleted_Cell] --> R3B[Charging_Dock]
    R3B -->|Charged_Core| ASM2[Power_Inverter]

    SW1[Cooling_Valve] -->|Valve Active| ASM2
    ASM2 -->|Stabilized_Bus| FINAL
```

* **Trampa experimental:** Con 3 ramas abiertas simultáneamente y 4 niveles de profundidad causal, `A0` sufre dos degradaciones críticas: (1) *greedy bias* intentando activar `Mechanical_Press`, `Power_Inverter` y `Central_Reactor` con solo 1 de sus 2 requisitos satisfechos, y (2) alternancia errática entre ramas lejanas, multiplicando la distancia recorrida y los fallos.
* **Mejora esperada:** `A4` mantiene compromiso por rama (*branch commitment*), reduce $E_{\text{fail}}$ en más de un $60\%$ respecto a `A0` y mejora el $\text{SPL}$ al cerrar ramas completas antes de converger en los nodos de ensamblaje.

---

### Escenario E6: Máquina de Estados Ambientales Irreversibles (*Hard-Order Lockout*)
* **Hipótesis principales evaluadas:** **H4** (`A4`), **H3** (`A3`) y **H2** (`A2`).
* **Dimensiones y topología:** Cámara de control de despresurización de 2 salas conectadas ($22 \times 18\text{ m}$), todos los dispositivos visibles tras una exploración breve.
* **Dinámica de la misión:** *"Execute the full airlock depressurization protocol and open the Exterior Hatch."*
* **Estructura causal sin inventario (6 mecanismos):**
  1. `Inner_Bulkhead_Seal` (sin requisitos).
  2. `Pressure_Equalizer` (requiere `Inner_Bulkhead_Seal` activo).
  3. `Oxygen_Scrubber` (requiere `Inner_Bulkhead_Seal` activo).
  4. `Vacuum_Pump` (requiere `Pressure_Equalizer` $\land$ `Oxygen_Scrubber` activos).
  5. `Safety_Interlock_Bypass` (requiere `Vacuum_Pump` activo; **PROHIBIDO** activar antes de `Vacuum_Pump`).
  6. `Exterior_Hatch` (meta final; requiere `Vacuum_Pump` $\land$ `Safety_Interlock_Bypass` activos).
* **Dos modos de evaluación:**
  * *Modo Tolerante:* una activación fuera de orden devuelve `FAILED` y suma $E_{\text{fail}}$.
  * *Modo Irreversible (*Hardcore*, 3 episodios):* activar `Safety_Interlock_Bypass` o `Exterior_Hatch` prematuramente dispara una falla crítica (`FATAL_ORDER_ERROR`) que termina el episodio con $S = 0$.
* **Trampa experimental:** Todos los switches son físicamente accesibles desde el primer turno sin requerir inventario portátil.
* **Mejora esperada:** Evalúa precisión pura de `completed_states_memory` y razonamiento causal en `A4`/`A3`, y verifica en modo *Hardcore* si `A2` logra pasar de fallo en el Episodio 1 a éxito limpio en el Episodio 2.

---

### Escenario E7: Laberinto Ocluido con Cuellos de Botella Dinámicos y Atajos
* **Hipótesis principales evaluadas:** Navegación algorítmica $XZ$, **H1b** (`A1b`) y **H4** (`A4`).
* **Dimensiones y topología:** Laberinto multi-habitación ($38 \times 38\text{ m}$) con alta densidad de tabiques opacos, corredores en U y dos puertas internas (`Shortcut_Door_A`, `Shortcut_Door_B`) que inicialmente obligan a rodeos largos ($> 30\text{ m}$).
* **Dinámica de la misión:** *"Locate the Maintenance Keys, open the internal corridors, retrieve the Blackbox, and extract it at the Beacon."*
* **Trampa experimental:** Al inicio el agente tiene observabilidad casi nula. Abrir `Shortcut_Door_A` modifica radicalmente el grafo topológico reduciendo la distancia al objetivo de $34\text{ m}$ a $10\text{ m}$. Además, incluye dos habitaciones sin salida con distractores.
* **Mejora esperada:** Valida la actualización dinámica del mapa de ocupación $XZ$ en todos los agentes y mide si `A1b` recalcula sus distancias A* inmediatamente tras abrir una puerta para explotar el atajo en lugar de desandar el camino largo.

---

### Escenario E8: Nave Industrial de Alta Entropía (Sobrecarga de Contexto y Dilución de Atención)
* **Hipótesis principales evaluadas:** **H5** (`A5`) y **H6** (`A6`).
* **Dimensiones y topología:** Gran galpón semi-abierto ($34 \times 26\text{ m}$) con baja oclusión para que el agente descubra rápidamente más de 20 entidades simultáneas.
* **Dinámica de la misión:** *"Restore auxiliary telemetry by locating the authentic diagnostic hardware and initializing the Aux_Beacon."*
* **Composición extrema (26 entidades totales):**
  * **6 entidades reales de misión:** Cadena de 2 niveles + requisito conjuntivo $A \land B$ (`Diagnostic_Probe`, `Calibration_Disk`, `Test_Bench`, `Power_Tap`, `Relay_Switch`, `Aux_Beacon`).
  * **16 objetos distractores/chatarra con descripciones verbosas** (35 a 55 palabras cada una, con terminología técnica plausible pero funcionalmente inertes).
  * **4 dispositivos operativos irrelevantes** (ej. `Coffee_Dispenser`, `Lighting_Panel`, `Vent_Fan`, `Announcement_Mic`) que son 100% accionables (`READY`) pero no contribuyen a la misión.
* **Trampa experimental:** Al acumular 10+ entidades en `remembered_entities` y 4 dispositivos distractores en `ready_targets`, los prompts extensos de `A0` (y potencialmente de `A6`) disparan el consumo de tokens por llamada y diluyen los pesos de atención de `kev-0.8b`, bajando la confianza de `Q2` y provocando interacciones con dispositivos irrelevantes.
* **Mejora esperada:** `A5` debe sostener alta tasa de éxito con una reducción de $45\%$ a $65\%$ en tokens totales. Este escenario también constituye la prueba de fuego para detectar si `A6` sufre sobrecarga de contexto al combinar múltiples hipótesis.

---

### Escenario E9: Protocolo de Transferencia *Cross-Task* (Entrenamiento $\rightarrow$ *Zero-Shot*)
* **Hipótesis principal evaluada:** **H2** (`A2`), frente a todos los agentes sin memoria persistente.
* **Diseño bifásico:**
  * **Fase 1 — `E9_Train` (3 episodios consecutivos):** Escena de $30 \times 24\text{ m}$ con 3 receptáculos, 3 ítems distribuidos en pares asimétricos, 2 distractores léxicos y 1 dispositivo con restricción negativa. `A2` ejecuta 3 episodios seguidos destilando principios abstractos (sin nombres propios).
  * **Fase 2 — `E9_Transfer_ZeroShot` (1 episodio inédito sin borrar memoria):** Nueva geometría ($32 \times 26\text{ m}$), nueva misión y **vocabulario completamente disjunto** (0 sustantivos en común con `E9_Train`), combinando un mini-DAG de 2 ramas, 2 entidades con propiedades físicas implícitas y 2 distractores.
* **Trampa experimental:** Mide simultáneamente dos fenómenos críticos documentados en V9:
  1. **Transferencia Positiva:** si `A2` supera a `A0` en el Episodio 1 de `E9_Transfer_ZeroShot` (mayor $S$, mayor $\text{SPL}$, menor $E_{\text{fail}}$).
  2. **Transferencia Negativa:** verifica que las reglas aprendidas en `E9_Train` no provoquen falsos descartes en `Q1` sobre materiales intermedios del DAG (el fallo específico observado en V9.1).

---

### Escenario E10: Estación Autónoma Completa (*Benchmark* Maestro Integrado)
* **Hipótesis principales evaluadas:** **H6** (`A6`) y comparación global entre todas las arquitecturas (`A0` a `A6`).
* **Dimensiones y topología:** Instalación completa de $46 \times 38\text{ m}$ dividida en 6 salas especializadas (Almacén, Laboratorio Químico, Sala de Servidores, Subestación Eléctrica, Cámara de Exclusa y Puente de Mando) conectadas por un corredor central y 2 puertas de seguridad.
* **Dinámica de la misión:** *"Restore station autonomy by repairing the chemical coolant loop, decrypting the command token, energizing the local substations, and booting the Command_Bridge."*
* **Integración balanceada de todos los ejes de dificultad (20 entidades totales):**
  * **Espacial:** Clústeres asimétricos en salas distantes + 1 atajo tras abrir la puerta de mantenimiento.
  * **Causal:** DAG de 2 ramas con 3 niveles de profundidad que convergen en `Command_Bridge`.
  * **Semántico:** 1 rama basada en propiedades químicas implícitas (sin palabras clave) + 1 restricción negativa excluyente.
  * **Ruido:** 6 distractores/chatarra y 2 dispositivos operativos irrelevantes.
* **Protocolo de ejecución:** 3 episodios consecutivos por semilla. Permite reportar en el informe tanto el desempeño ***Zero-Shot* (Episodio 1)** como el desempeño **Consolidado tras aprendizaje (Episodio 3)**.

---

## 4. Matriz de Trazabilidad: Hipótesis $\times$ Escenarios

| Escenario | Dimensión / Entidades | Hipótesis Principal | Hipótesis Secundarias | Fallo Esperado en `A0` (Control) | Métrica Discriminante Clave |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **E1. Archipiélago Logístico** | $42 \times 42\text{ m}$ / 10 | **H1a, H1b** | H2, H5 | Ping-pong entre alas ($\text{SPL} < 0.50$) | $\text{SPL}$, distancia $L$ (m) |
| **E2. Circuito *Pick-and-Drop*** | $36 \times 28\text{ m}$ / 12 | **H1b** | H4, H2 | Abandona salas sin completar el par local | $\text{SPL}$, llamadas totales `Q2` |
| **E3. Lab. Propiedades Implícitas** | $28 \times 20\text{ m}$ / 12 | **H3** | H2 | Falsos `USELESS_SCRAP` en `Q1` $\rightarrow$ Timeout | Tasa de Éxito $S$, $E_{Q1}$ |
| **E4. Negaciones y Exclusiones** | $26 \times 22\text{ m}$ / 11 | **H3** | H2, H4 | *Negation blindness* y *lexical hijacking* | $E_{\text{neg}}$, $E_{\text{fail}}$, $S$ |
| **E5. Megagrafo DAG 3 Ramas** | $38 \times 30\text{ m}$ / 18 | **H4** | H1b, H5 | *Greedy bias* y zigzagueo entre ramas | $E_{\text{fail}}$, $\text{SPL}$, $P_{\text{sub}}$ |
| **E6. Estados Irreversibles** | $22 \times 18\text{ m}$ / 6 | **H4, H3** | H2 | Activación prematura $\rightarrow$ `FATAL_ORDER_ERROR` | $S$ (Ep. 1 vs Ep. 2), $E_{\text{fail}}$ |
| **E7. Laberinto con Atajos** | $38 \times 38\text{ m}$ / 10 | **H1b** | H4, Base $XZ$ | No explota atajo tras abrir puertas | $\text{SPL}$, tiempo exploración |
| **E8. Nave de Alta Entropía** | $34 \times 26\text{ m}$ / 26 | **H5** | H6, H3 | Dilución de atención y exceso de tokens | Tokens totales, $S$, Conf. `Q2` |
| **E9. Transferencia *Cross-Task*** | $32 \times 26\text{ m}$ / 12 | **H2** | H3, H6 | Sin memoria ni mejora entre tareas | $\Delta \text{SPL}$ *Zero-Shot*, $E_{Q1}$ |
| **E10. Estación Autónoma (Final)** | $46 \times 38\text{ m}$ / 20 | **H6** | Todas | Acumulación de fallos semánticos y bajo $\text{SPL}$ | Puntaje compuesto ($S$, $\text{SPL}$, Tokens) |

---

## 5. Especificación del Generador Procedural en Unity y Plan Estadístico

Para garantizar reproducibilidad absoluta sin construir escenas a mano, el script orquestador en Unity (`ProceduralBenchmarkRunner.cs`) generará automáticamente la geometría, las entidades y el agente a partir de definiciones declarativas JSON.

### 5.1. Esquema Declarativo de Escenario (`ScenarioBlueprint`)

Cada escenario `E1`–`E10` se describe mediante un archivo JSON con los siguientes bloques:

* **`geometry`:** Lista de habitaciones rectangulares (`x, z, width, depth`), muros internos con aberturas para puertas (`wallSegments`) y punto de inicio del agente (`agentSpawn`).
* **`entities`:** Lista de objetos con `id`, `type`, `description`, `groundTruthRole` (`PICKUP_ITEM`, `ENVIRONMENT_DEVICE`, `USELESS_SCRAP`), posición nominal o zona de *spawn* (parametrizable por semilla), `requiredItems`, `forbiddenItems`, `requiredActiveEntities`, `consumesRequiredItems`, `grantsItems`, `opensPassage` (bool), `isFatalOnWrongOrder` (bool) e `isFinalGoal` (bool).
* **`optimalOrder`:** Conjunto de secuencias válidas de hitos que permite al generador calcular automáticamente la longitud mínima exacta $L^*$ en metros mediante el mismo A* del agente antes de iniciar el episodio.
* **`seeds`:** Lista de 3 semillas deterministas por escenario que varían las posiciones exactas de las entidades dentro de sus zonas válidas y la rotación inicial del agente, manteniendo idéntica dificultad topológica para todas las variantes `A0`–`A6`.

### 5.2. Volumen Experimental y Análisis Estadístico para el Informe

* **Cobertura principal:** $10\text{ escenarios} \times 3\text{ semillas} = 30\text{ entornos deterministas únicos}$ evaluados sobre los **8 agentes** (`A0`, `A1a`, `A1b`, `A2`, `A3`, `A4`, `A5`, `A6`), totalizando **$240$ corridas base**, más las repeticiones episódicas en `E6` (modo *Hardcore*), `E9` (3 episodios de entrenamiento + *Zero-Shot*) y `E10` (3 episodios consolidados).
* **Almacenamiento unificado:** Cada corrida se guarda automáticamente en formato JSON detallado (traza completa de decisiones cognitivas y trayectorias) y en un registro tabular consolidado `benchmark_results_master.csv` listo para análisis en Python (`pandas`/`matplotlib`).
* **Tratamiento estadístico propuesto para el paper:**
  1. Reporte por escenario y global de **Media $\pm$ Desviación Estándar** (y Mediana / IQR para latencias y tokens).
  2. **Pruebas pareadas contra la línea base `A0`** sobre exactamente las mismas semillas: prueba de McNemar para Tasa de Éxito ($S$) y prueba de rangos con signo de Wilcoxon para $\text{SPL}$, tokens totales y $E_{\text{fail}}$.
  3. **Gráficos clave para el informe:**
     * *Frontera de Pareto:* Tokens Totales por Misión vs. $\text{SPL}$ Promedio (comparando `A0`–`A6`).
     * *Mapa de Calor (Heatmap):* Tasa de Éxito y $\text{SPL}$ en la matriz $8\text{ Agentes} \times 10\text{ Escenarios}$.
     * *Curvas de Aprendizaje y Transferencia:* Evolución de $\text{SPL}$ en `E9` y `E10` (Episodios 1 a 3) para `A2` y `A6` frente a `A0`.
     * *Estudio de Ablación de Errores:* Descomposición porcentual de fallos ($E_{Q1}$ vs. $E_{\text{neg}}$ vs. $E_{\text{fail}}$ vs. *Timeout*) demostrando qué mecanismo elimina cada clase de error.