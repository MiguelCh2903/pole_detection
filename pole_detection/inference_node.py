"""
Object detection node for segmentation mask generation using YOLOv8.

This ROS2 node performs real-time object detection and publishes binary
segmentation masks. It supports GPU acceleration (TensorRT) with automatic
CPU fallback (ONNX) for optimal performance across different hardware configurations.

Author: Miguel Chumacero
License: Apache-2.0
"""

import os
import threading
import time
from collections import deque

import yaml
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Float32
from cv_bridge import CvBridge

# GPU detection
try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    CUDA_AVAILABLE = False


class ModelWrapper:
    """Thread-safe wrapper for YOLOv8 segmentation model.

    Ensures concurrent access to the model is properly synchronized
    across multiple camera worker threads.
    """

    def __init__(self, model):
        """Initialize model wrapper.

        Args:
            model: YOLO model instance from ultralytics
        """
        self.model = model
        self.lock = threading.Lock()

    def predict(self, image, conf=0.5):
        """Thread-safe prediction method.

        Args:
            image: numpy array (BGR format) for inference
            conf: Confidence threshold for detections

        Returns:
            Ultralytics Results object
        """
        with self.lock:
            results = self.model(image, conf=conf, verbose=False)
            # Clear GPU cache after prediction to prevent memory accumulation
            if CUDA_AVAILABLE:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            return results[0] if results else None


class CameraWorker:
    """Worker class for processing camera streams.

    Each camera gets its own worker thread that handles:
    - Image subscription and buffering
    - Object detection inference
    - Segmentation mask generation
    - Publishing results and metrics
    """

    def __init__(
        self,
        node,
        cam_cfg,
        model_wrapper,
        bridge,
        target_class_id=None,
        class_name=None,
    ):
        """Initialize camera worker.

        Args:
            node: Parent ROS2 node
            cam_cfg: Camera configuration dictionary
            model_wrapper: Thread-safe model wrapper
            bridge: CvBridge instance for image conversion
            target_class_id: Class ID to filter (None = all classes)
            class_name: Name of the target class for visualization
        """
        self.node = node
        self.topic = cam_cfg["topic"]
        self.name = cam_cfg.get("name", self.topic.replace("/", "_"))
        self.max_size = cam_cfg.get("max_size", 640)
        self.confidence = cam_cfg.get("confidence", 0.5)
        self.mode = cam_cfg.get("mode", "latest")
        self.buffer_size = cam_cfg.get("buffer_size", 4)
        self.compressed_input = cam_cfg.get("compressed", False)

        self.model_wrapper = model_wrapper
        self.bridge = bridge
        self.target_class_id = target_class_id

        # GPU configuration
        self.use_gpu = cam_cfg.get("use_gpu", CUDA_AVAILABLE)
        if self.use_gpu and not CUDA_AVAILABLE:
            node.get_logger().warn(
                f"[{self.name}] GPU requested but not available, using CPU"
            )
            self.use_gpu = False

        # Configure QoS profile based on processing mode
        qos_profile = self._configure_qos()

        # Setup publishers - use RELIABLE for mask output (RViz2 compatibility)
        mask_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        mask_topic = cam_cfg.get("mask_topic", f"{self.topic}/mask")
        self.mask_pub = node.create_publisher(Image, mask_topic, mask_qos)
        
        # Publisher for overlay visualization
        overlay_topic = cam_cfg.get("overlay_topic", f"{self.topic}/overlay")
        self.overlay_pub = node.create_publisher(Image, overlay_topic, mask_qos)
        self.publish_overlay = cam_cfg.get("publish_overlay", True)
        
        self.fps_pub = node.create_publisher(Float32, f"~/metrics/{self.name}/fps", 1)
        self.latency_pub = node.create_publisher(
            Float32, f"~/metrics/{self.name}/latency_ms", 1
        )

        # Setup subscriber
        cb_group = getattr(node, "callback_group", None)
        if self.compressed_input:
            self.sub = node.create_subscription(
                CompressedImage,
                self.topic,
                self._on_compressed_msg,
                qos_profile,
                callback_group=cb_group,
            )
        else:
            self.sub = node.create_subscription(
                Image,
                self.topic,
                self._on_image_msg,
                qos_profile,
                callback_group=cb_group,
            )

        # Frame buffering
        self.queue = deque(maxlen=self.buffer_size)
        self.latest_frame = None
        self.lock = threading.Lock()
        self.running = True
        
        # Rate limiting to prevent memory overload
        self.last_process_time = 0
        self.min_process_interval = 0.033  # ~30 FPS max

        # Start processing thread
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def _configure_qos(self):
        """Configure QoS profile based on processing mode.

        Returns:
            QoSProfile: Configured QoS profile
        """
        if self.mode == "buffered":
            return QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=self.buffer_size,
            )
        else:
            return QoSProfile(
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=1,
            )

    def stop(self):
        """Stop the worker thread gracefully."""
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)

    def _on_image_msg(self, msg):
        """Callback for raw image messages."""
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self._handle_new_frame(cv_img, msg.header)
        except Exception as e:
            self.node.get_logger().error(f"[{self.name}] Image conversion failed: {e}")

    def _on_compressed_msg(self, msg):
        """Callback for compressed image messages."""
        try:
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            cv_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if cv_img is not None:
                self._handle_new_frame(cv_img, msg.header)
        except Exception as e:
            self.node.get_logger().error(
                f"[{self.name}] Compressed image decode failed: {e}"
            )

    def _handle_new_frame(self, cv_img, header):
        """Handle incoming frame based on processing mode.

        Args:
            cv_img: OpenCV image (BGR)
            header: ROS message header
        """
        receive_time = time.time()
        item = (cv_img, header, receive_time)

        if self.mode == "buffered":
            self.queue.append(item)
        else:
            # Mode 'latest': always replace with newest frame for low latency
            with self.lock:
                self.latest_frame = item

    def _resize_keep_aspect(self, cv_img):
        """Resize image maintaining aspect ratio.

        Args:
            cv_img: OpenCV image (BGR)

        Returns:
            cv_img: Resized OpenCV image
        """
        h, w = cv_img.shape[:2]
        if max(w, h) <= self.max_size:
            return cv_img

        scale = self.max_size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(cv_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    def _worker_loop(self):
        """Main processing loop for the worker thread.

        Continuously processes frames from the queue/buffer, runs inference,
        generates masks, and publishes results.
        """
        fps_counter = 0
        fps_start_time = time.time()

        while rclpy.ok() and self.running:
            # Rate limiting check
            current_time = time.time()
            if current_time - self.last_process_time < self.min_process_interval:
                time.sleep(0.005)
                continue
            
            # Get next frame to process
            item = self._get_next_frame()
            if item is None:
                time.sleep(0.01)
                continue

            cv_img, header, receive_time = item

            try:
                # Preprocess image
                img_resized = self._resize_keep_aspect(cv_img)

                # Run inference
                results = self.model_wrapper.predict(
                    img_resized, conf=self.confidence
                )

                # Generate segmentation mask from YOLOv8 results
                mask = self._generate_mask_from_yolo(img_resized.shape, results)

                # Resize mask to original resolution if needed
                if mask.shape[:2] != cv_img.shape[:2]:
                    mask = cv2.resize(
                        mask,
                        (cv_img.shape[1], cv_img.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )

                # Publish mask
                self._publish_mask(mask, header)
                
                # Publish overlay visualization
                if self.publish_overlay:
                    self._publish_overlay(cv_img, mask, header)

                # Publish metrics
                self._publish_metrics(receive_time, fps_counter, fps_start_time)
                fps_counter += 1

                # Reset FPS counter and log every second
                current_time = time.time()
                if current_time - fps_start_time > 1.0:
                    actual_fps = fps_counter / (current_time - fps_start_time)
                    self.node.get_logger().info(
                        f"[{self.name}] FPS: {actual_fps:.1f}, Latency: {(current_time - receive_time)*1000:.1f}ms"
                    )
                    fps_counter = 0
                    fps_start_time = current_time
                
                # Update last process time
                self.last_process_time = current_time
                
                # Explicitly delete large arrays to free memory faster
                del cv_img, img_resized, mask, results

            except Exception as e:
                self.node.get_logger().error(f"[{self.name}] Processing error: {e}")
                time.sleep(0.1)

    def _get_next_frame(self):
        """Get next frame to process based on mode.

        Returns:
            tuple or None: (cv_img, header, receive_time) or None
        """
        if self.mode == "buffered":
            try:
                return self.queue.popleft()
            except IndexError:
                return None
        else:
            # Mode 'latest': get the most recent frame and discard it
            with self.lock:
                if self.latest_frame is None:
                    return None
                frame = self.latest_frame
                self.latest_frame = None  # Clear immediately
                return frame

    def _generate_mask_from_yolo(self, img_shape, results):
        """Generate binary segmentation mask from YOLOv8 results.

        Args:
            img_shape: Image shape tuple (height, width, channels)
            results: YOLOv8 Results object

        Returns:
            np.ndarray: Binary mask (uint8, 0-255)
        """
        h, w = img_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        # Return empty mask if no results
        if results is None:
            return mask

        # Check if we have segmentation masks
        if results.masks is not None:
            # Filter by target class if specified
            if self.target_class_id is not None and results.boxes is not None:
                class_ids = results.boxes.cls.cpu().numpy()
                mask_indices = np.where(class_ids == self.target_class_id)[0]
                
                if len(mask_indices) > 0:
                    # Combine all masks for target class
                    for idx in mask_indices:
                        seg_mask = results.masks.data[idx].cpu().numpy()
                        # Resize mask to image size
                        seg_mask = cv2.resize(seg_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                        mask[seg_mask > 0.5] = 255
                        # Free GPU tensor memory
                        del seg_mask
            else:
                # Use all masks
                for seg_mask in results.masks.data:
                    seg_mask = seg_mask.cpu().numpy()
                    # Resize mask to image size
                    seg_mask = cv2.resize(seg_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                    mask[seg_mask > 0.5] = 255
                    # Free GPU tensor memory
                    del seg_mask
        
        # Fallback to bounding boxes if no segmentation masks
        elif results.boxes is not None:
            boxes = results.boxes.xyxy.cpu().numpy().astype(np.int32)
            
            # Filter by target class if specified
            if self.target_class_id is not None:
                class_ids = results.boxes.cls.cpu().numpy()
                mask_indices = np.where(class_ids == self.target_class_id)[0]
                boxes = boxes[mask_indices]
            
            # Fill bounding boxes
            for box in boxes:
                x1, y1, x2, y2 = box
                x1 = np.clip(x1, 0, w)
                y1 = np.clip(y1, 0, h)
                x2 = np.clip(x2, 0, w)
                y2 = np.clip(y2, 0, h)
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = 255

        return mask

    def _publish_mask(self, mask, original_header):
        """Publish binary segmentation mask.

        Args:
            mask: Binary mask array (H, W, uint8)
            original_header: Original ROS header for frame synchronization
        """
        try:
            msg = self.bridge.cv2_to_imgmsg(mask, encoding="mono8")
            msg.header = original_header
            msg.header.stamp = self.node.get_clock().now().to_msg()
            self.mask_pub.publish(msg)
        except Exception as e:
            self.node.get_logger().error(f"[{self.name}] Mask publishing failed: {e}")
    
    def _publish_overlay(self, image, mask, original_header):
        """Publish image with mask overlay for visualization.

        Args:
            image: Original BGR image
            mask: Binary mask array (H, W, uint8)
            original_header: Original ROS header for frame synchronization
        """
        try:
            # Create colored overlay (green for detected regions) - optimized
            overlay = image.copy()
            mask_bool = mask > 0
            if mask_bool.any():  # Solo procesar si hay detecciones
                overlay[mask_bool] = (overlay[mask_bool] * 0.4 + np.array([0, 255, 0], dtype=np.uint8) * 0.6).astype(np.uint8)
            
            msg = self.bridge.cv2_to_imgmsg(overlay, encoding="bgr8")
            msg.header = original_header
            msg.header.stamp = self.node.get_clock().now().to_msg()
            self.overlay_pub.publish(msg)
        except Exception as e:
            self.node.get_logger().error(f"[{self.name}] Overlay publishing failed: {e}")

    def _publish_metrics(self, receive_time, fps_counter, fps_start_time):
        """Publish performance metrics.

        Args:
            receive_time: Frame receive timestamp
            fps_counter: Current FPS counter value
            fps_start_time: FPS measurement start time
        """
        # Latency
        latency_ms = (time.time() - receive_time) * 1000
        latency_msg = Float32()
        latency_msg.data = float(latency_ms)
        self.latency_pub.publish(latency_msg)

        # FPS (published every second)
        if time.time() - fps_start_time >= 1.0:
            fps_msg = Float32()
            fps_msg.data = float(fps_counter)
            self.fps_pub.publish(fps_msg)


class SegmentationMaskNode(Node):
    """ROS2 node for object detection and segmentation mask generation.

    This node loads a detection model and processes multiple camera streams
    in parallel, publishing binary segmentation masks for detected objects.
    """

    def __init__(self):
        """Initialize the segmentation mask node."""
        super().__init__("segmentation_mask_node")

        # Enable concurrent callback execution
        self.callback_group = ReentrantCallbackGroup()

        # Load configuration
        # Try to find config file in the share directory (installed package)
        try:
            from ament_index_python.packages import get_package_share_directory

            default_config = os.path.join(
                get_package_share_directory("pole_detection"), "config", "detector.yaml"
            )
        except:
            # Fallback to development workspace
            default_config = os.path.join(
                os.path.dirname(__file__), "..", "config", "detector.yaml"
            )

        self.declare_parameter("config_file", default_config)
        cfg_file = self.get_parameter("config_file").get_parameter_value().string_value

        if not os.path.isabs(cfg_file):
            cfg_file = os.path.abspath(cfg_file)

        if not os.path.exists(cfg_file):
            self.get_logger().error(f"Config file not found: {cfg_file}")
            raise FileNotFoundError(f"Missing config file: {cfg_file}")

        with open(cfg_file, "r") as f:
            cfg = yaml.safe_load(f)

        # Log GPU availability
        self._log_hardware_info()

        # Load detection model
        self.model_wrapper = self._load_model(cfg)

        # Initialize camera workers
        self.bridge = CvBridge()
        self.workers = {}
        self._initialize_workers(cfg)

        self.get_logger().info(f"Node initialized with {len(self.workers)} camera(s)")

    def _log_hardware_info(self):
        """Log hardware acceleration information."""
        if CUDA_AVAILABLE:
            self.get_logger().info(
                f"CUDA available - GPU: {torch.cuda.get_device_name(0)}"
            )
            self.get_logger().info(f"CUDA version: {torch.version.cuda}")
        else:
            self.get_logger().info("CUDA not available - using CPU")

    def _load_model(self, cfg):
        """Load YOLOv8 segmentation model with TensorRT or ONNX backend.

        Args:
            cfg: Configuration dictionary

        Returns:
            ModelWrapper: Thread-safe model wrapper

        Raises:
            RuntimeError: If model loading fails
        """
        try:
            from ultralytics import YOLO

            model_cfg = cfg.get("model", {})
            
            # Helper function to resolve paths
            def resolve_path(path):
                if not path:
                    return None
                if os.path.isabs(path):
                    return path if os.path.exists(path) else None
                
                # Try relative to workspace root
                workspace_path = os.path.join("/home/miguel/multipacha_ws", path)
                if os.path.exists(workspace_path):
                    return workspace_path
                
                # Try relative to src directory
                src_path = os.path.join("/home/miguel/multipacha_ws/src/pole_detection", path)
                if os.path.exists(src_path):
                    return src_path
                
                return None
            
            # Try TensorRT first if GPU is available
            if CUDA_AVAILABLE:
                tensorrt_path = resolve_path(model_cfg.get("tensorrt", ""))
                if tensorrt_path:
                    self.get_logger().info(f"Loading TensorRT model: {tensorrt_path}")
                    model = YOLO(tensorrt_path, task='segment')
                    self.get_logger().info("TensorRT model loaded successfully")
                    return ModelWrapper(model)
                else:
                    self.get_logger().warn(
                        f"TensorRT model not found, falling back to ONNX"
                    )
            
            # Fallback to ONNX
            onnx_path = resolve_path(model_cfg.get("onnx", ""))
            if onnx_path:
                self.get_logger().info(f"Loading ONNX model: {onnx_path}")
                model = YOLO(onnx_path, task='segment')
                self.get_logger().info("ONNX model loaded successfully")
                return ModelWrapper(model)
            else:
                raise FileNotFoundError(
                    f"No valid model found. Check paths in config:\n"
                    f"  TensorRT: {model_cfg.get('tensorrt', 'not specified')}\n"
                    f"  ONNX: {model_cfg.get('onnx', 'not specified')}"
                )

        except Exception as e:
            self.get_logger().error(f"Model loading failed: {e}")
            raise RuntimeError(f"Failed to load YOLOv8 model: {e}")

    def _initialize_workers(self, cfg):
        """Initialize camera workers from configuration.

        Args:
            cfg: Configuration dictionary
        """
        global_mode = cfg.get("mode", "latest")
        target_class_id = cfg.get("target_class_id", 1)
        target_class_name = cfg.get("target_class_name", "object")

        cameras = cfg.get("cameras", [])
        for cam_cfg in cameras:
            # Apply global mode if not specified
            if "mode" not in cam_cfg:
                cam_cfg["mode"] = global_mode

            # Skip disabled cameras
            if not cam_cfg.get("enabled", True):
                self.get_logger().info(
                    f"Camera {cam_cfg.get('name', 'unknown')} disabled, skipping"
                )
                continue

            # Create worker
            worker = CameraWorker(
                self,
                cam_cfg,
                self.model_wrapper,
                self.bridge,
                target_class_id=target_class_id,
                class_name=target_class_name,
            )
            self.workers[cam_cfg["topic"]] = worker
            self.get_logger().info(f"Initialized worker: {worker.name}")

    def destroy_node(self):
        """Clean up resources before node shutdown."""
        self.get_logger().info("Shutting down workers...")
        for worker in self.workers.values():
            worker.stop()
        super().destroy_node()


def main(args=None):
    """Main entry point for the node.

    Args:
        args: Command line arguments
    """
    rclpy.init(args=args)
    node = None

    try:
        node = SegmentationMaskNode()
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        if node:
            node.get_logger().error(f"Fatal error: {e}")
    finally:
        if node:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
