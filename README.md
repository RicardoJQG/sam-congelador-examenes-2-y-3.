# SAM · Gemelo digital de un congelador de medicamentos

Proyecto de Sistemas Avanzados de Medición. El modelo calcula la evolución
térmica del aire, las paredes y el medicamento con regulación del termostato,
fuga por el sello, aperturas de puerta y falla de refrigeración. La cadena de
medición simula RTD, NTC y lectura de pared, con calibración en baños virtuales,
validación independiente y propagación de incertidumbre mediante Monte Carlo.

La rama `examen-2` contiene la entrega reproducible. La rama `examen-3` parte
de la misma base, con mediciones y temperaturas de referencia en archivos
separados para evaluar los estimadores.

## Reproducir la simulación y los resultados

Desde la raíz del repositorio, con **Python 3.14**:

```bash
python -m pip install -r requirements.txt
python examen2.py
```

El mismo archivo ejecuta todos los pasos en orden. Por defecto regenera las
salidas bajo `resultados/`. Usa una carpeta nueva para conservar los resultados
que ya tengas:

```bash
python examen2.py --salida resultados_reproducidos
```

| Salida | Contenido |
| --- | --- |
| `paso_01/` | Balances térmicos, ensayos con extracción constante y comprobación del paso de integración. |
| `paso_02/` | Series de temperatura, eventos de puerta y gráficas de la operación con termostato. |
| `final/` | Cadena ideal, validación de baños, propagación de incertidumbre, métricas y convergencia de Monte Carlo. |
| `final/mediciones_*.csv` y `final/verdad_*.csv` | Lecturas disponibles para los estimadores y temperaturas simuladas de referencia. Los índices 0–3 representan nominal, fuga doble, mejora de NTC y falla. |
