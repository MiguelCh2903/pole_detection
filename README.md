**Pole Detection — README**

Nodo de inferencia optimizado para ROS2 Jazzy usando RF-DETR. Diseñado para alto rendimiento en CPU con soporte multi-hilo y gestión eficiente de ancho de banda.

**Características Principales**
- **Multi-threading Real**: Usa `ReentrantCallbackGroup` y `MultiThreadedExecutor` para procesar cámaras en paralelo.
- **Gestión de Ancho de Banda**: Soporte nativo para suscripción y publicación de imágenes comprimidas (`CompressedImage`).
- **Modos de Operación**:
  - `latest`: Prioriza baja latencia (QoS Best Effort, descarta frames viejos).
  - `buffered`: Prioriza completitud (QoS Reliable, cola FIFO).
- **Métricas en Tiempo Real**: Publica FPS y latencia por cámara.
- **Thread-Safe**: Inferencia segura con bloqueo de recursos compartidos.

**Requisitos**
- **ROS2**: Jazzy (o compatible: Humble, Iron).
- **Python**: 3.10+
- **Dependencias**:
  ```bash
  pip install rfdetr supervision
  # Asegúrate de tener opencv-python, numpy, pillow instalados
  ```

**Configuración (`config/detector.yaml`)**

El nodo es altamente configurable. Ejemplo de parámetros nuevos:

```yaml
model:
  weights: "/path/to/checkpoint.pth"
  optimize: true  # Aplica optimizaciones de inferencia (JIT/compile)

mode: latest  # 'latest' (rápido) o 'buffered' (seguro)

cameras:
  - name: cam_left
    topic: /camera_left/image_raw/compressed
    pub_topic: /camera_left/detections
    enabled: true           # Activar/desactivar cámara individualmente
    compressed: true        # Input es CompressedImage?
    publish_compressed: true # Output como CompressedImage? (Recomendado: true)
    jpeg_quality: 85        # Calidad de compresión (1-100)
    max_size: 640          # Redimensionar para inferencia (menor = más rápido)
    confidence: 0.5
    buffer_size: 4
```

**Métricas y Monitoreo**

El nodo publica métricas de rendimiento para cada cámara activa:
- `~/metrics/<camera_name>/fps`: Frames procesados por segundo.
- `~/metrics/<camera_name>/latency_ms`: Latencia total (desde captura hasta publicación).

**Construir y Ejecutar**

```bash
# Construir
colcon build --packages-select pole_detection
source install/setup.bash

# Ejecutar
ros2 run pole_detection pole_detection_inference

# Con configuración personalizada
ros2 run pole_detection pole_detection_inference --ros-args -p config_file:=/ruta/a/mi_config.yaml
```

**Optimización para CPU**
1. Usa `publish_compressed: true` para reducir drásticamente el uso de CPU/Red en la publicación.
2. Ajusta `max_size` a 512 o 640.
3. Usa `mode: latest` para evitar acumulación de lag.
4. Asegúrate de que `optimize: true` esté activado en la config del modelo.
