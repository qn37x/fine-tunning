# `b30_real_iphone_vlm` — Pipeline de ingesta de fotos reales de iPhone (Stage-2 VLM)

Este paquete incorpora capturas fotográficas reales (y un seed degradado inicial para llevar `stage2_vlm_test_ood_mlx.jsonl` por encima de 60 filas) con las condiciones reales de cámara de iPhone que degradan los VLM en dispositivo:

1. **`receipt_angled_glare`**: recibos y tickets térmicos fotografiados en ángulo con brillo/reflejo especular.
2. **`postit_low_light`**: post-its y notas escritas a mano con poca luz cálida y sombra.
3. **`handwritten_calendar`**: calendarios de pared, escritorio o refrigerador escritos a mano.
4. **`illegible_512px_honest`**: casos donde fechas, horas o montos resultan genuinamente ilegibles a **512px** (modo `vlm_map_reduce_batch`) o por reflejo/desenfoque severo en **1024px** (`vlm_direct`), entrenando y evaluando **abstención honesta sin alucinar horarios ni llamadas a herramientas**.

## Paridad exacta de imagen con Livii iOS

- Auto-rotación EXIF (`ImageOps.exif_transpose`) y eliminación automática de metadatos EXIF/GPS al guardar.
- **`vlm_direct`**: lado mayor `<= 1024px`, JPEG calidad `82` (`0.82`).
- **`vlm_map_reduce_batch`**: lado mayor `<= 512px`, JPEG calidad `82` (`0.82`).
- Soporte para `.jpg`, `.jpeg`, `.png`, `.webp` y `.heic`/`.heif` (si `pillow-heif` está instalado).

## Cómo incorporar tus 20–30 fotos reales de iPhone

1. Copia tus fotos originales en `generated/v4/b30_real_iphone_vlm/raw_photos/` (o súbelas directamente en el chat para etiquetarlas).
2. Agrega las entradas etiquetadas en el arreglo `"entries"` de `real_photos_manifest.json` siguiendo `"example_entries"`.
3. Ejecuta el pipeline con re-exportación y QA gate estricto:

```bash
python3 generated/v4/b30_real_iphone_vlm/ingest_real_iphone_vlm.py \
  --manifest generated/v4/b30_real_iphone_vlm/real_photos_manifest.json \
  --reexport
```

Para regenerar el seed inicial degradado (56 filas: 44 `test_ood`, 8 `train`, 4 `valid`):

```bash
python3 generated/v4/b30_real_iphone_vlm/ingest_real_iphone_vlm.py \
  --generate-seed \
  --reexport
```
