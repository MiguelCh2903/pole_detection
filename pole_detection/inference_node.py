import os
import threading
import time
from collections import deque
import yaml
import copy

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Float32
from cv_bridge import CvBridge
import cv2

from PIL import Image as PILImage
import numpy as np


class ModelWrapper:
    """Thread-safe wrapper for the object detection model."""
    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()

    def predict(self, image, threshold=0.5):
        with self.lock:
            return self.model.predict(image, threshold=threshold)


class CameraWorker:
    def __init__(
        self, node, cam_cfg, model_wrapper, bridge, target_class_id=None, class_name=None
    ):
        self.node = node
        self.topic = cam_cfg.get("topic")
        self.name = cam_cfg.get("name", self.topic.replace("/", "_"))
        self.save_images = cam_cfg.get("save_images", False)
        self.save_path = cam_cfg.get("save_path", "/tmp/pole_detection")
        self.max_size = cam_cfg.get("max_size", 800)
        self.confidence = cam_cfg.get("confidence", 0.5)
        self.mode = cam_cfg.get("mode", "latest")
        self.buffer_size = cam_cfg.get("buffer_size", 8)
        self.publish_compressed = cam_cfg.get("publish_compressed", True)
        self.jpeg_quality = cam_cfg.get("jpeg_quality", 80)

        os.makedirs(self.save_path, exist_ok=True)

        self.model_wrapper = model_wrapper
        self.bridge = bridge
        self.target_class_id = target_class_id
        self.class_name = class_name or str(target_class_id)

        # Configure QoS based on mode
        if self.mode == "buffered":
            qos_profile = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=self.buffer_size
            )
        else:
            qos_profile = QoSProfile(
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=1
            )

        # Publisher
        pub_topic = cam_cfg.get("pub_topic", self.topic + "/detections")
        if self.publish_compressed:
            self.pub = node.create_publisher(CompressedImage, pub_topic, qos_profile)
        else:
            self.pub = node.create_publisher(Image, pub_topic, qos_profile)

        # Metrics publishers
        self.fps_pub = node.create_publisher(Float32, f"~/metrics/{self.name}/fps", 1)
        self.latency_pub = node.create_publisher(Float32, f"~/metrics/{self.name}/latency_ms", 1)

        # Input subscription
        self.compressed_input = cam_cfg.get("compressed", False)
        
        # Use a ReentrantCallbackGroup for the node if available, else default
        cb_group = getattr(node, 'callback_group', None)

        if self.compressed_input:
            self.sub = node.create_subscription(
                CompressedImage, 
                self.topic, 
                self.on_compressed_msg, 
                qos_profile,
                callback_group=cb_group
            )
        else:
            self.sub = node.create_subscription(
                Image, 
                self.topic, 
                self.on_image_msg, 
                qos_profile,
                callback_group=cb_group
            )

        # Queue stores tuples: (cv_img, header, receive_time)
        self.queue = deque(maxlen=self.buffer_size)
        self.latest_frame = None # (cv_img, header, receive_time)
        self.lock = threading.Lock()
        self.running = True

        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)

    def on_image_msg(self, msg):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self._handle_new_frame(cv_img, msg.header)
        except Exception as e:
            self.node.get_logger().error(f"[{self.name}] Failed to convert image: {e}")

    def on_compressed_msg(self, msg):
        try:
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            cv_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if cv_img is not None:
                self._handle_new_frame(cv_img, msg.header)
        except Exception as e:
            self.node.get_logger().error(f"[{self.name}] Failed to decode compressed image: {e}")

    def _handle_new_frame(self, cv_img, header):
        receive_time = time.time()
        item = (cv_img, header, receive_time)
        
        if self.mode == "buffered":
            # deque automatically discards oldest if full
            self.queue.append(item)
        else:
            with self.lock:
                self.latest_frame = item

    def _resize_keep_aspect(self, pil_img):
        w, h = pil_img.size
        max_size = self.max_size
        if max(w, h) <= max_size:
            return pil_img
        if w >= h:
            new_w = max_size
            new_h = int(h * (max_size / w))
        else:
            new_h = max_size
            new_w = int(w * (max_size / h))
        return pil_img.resize((new_w, new_h))

    def _worker_loop(self):
        fps_counter = 0
        fps_start_time = time.time()

        while rclpy.ok() and self.running:
            item = None
            if self.mode == "buffered":
                try:
                    item = self.queue.popleft()
                except IndexError:
                    item = None
            else:
                with self.lock:
                    if self.latest_frame is not None:
                        item = self.latest_frame
                        self.latest_frame = None

            if item is None:
                time.sleep(0.01)
                continue

            cv_img, header, receive_time = item
            process_start_time = time.time()

            try:
                # Convert BGR (OpenCV) to RGB (PIL)
                # Optimization: Use cvtColor instead of manual numpy slicing if possible, 
                # but PIL.Image.fromarray handles it well.
                pil = PILImage.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
                pil = self._resize_keep_aspect(pil)

                # Run inference (Thread-safe)
                detections = self.model_wrapper.predict(pil, threshold=self.confidence)

                # Filter detections
                self._filter_detections(detections)

                # Annotate
                annotated_pil = self._annotate_image(pil, detections)

                # Save if requested
                if self.save_images:
                    self._save_image(annotated_pil)

                # Publish
                self._publish_result(annotated_pil, header)

                # Metrics
                latency = (time.time() - receive_time) * 1000
                msg_lat = Float32()
                msg_lat.data = float(latency)
                self.latency_pub.publish(msg_lat)

                fps_counter += 1
                if time.time() - fps_start_time > 1.0:
                    msg_fps = Float32()
                    msg_fps.data = float(fps_counter)
                    self.fps_pub.publish(msg_fps)
                    fps_counter = 0
                    fps_start_time = time.time()

            except Exception as e:
                self.node.get_logger().error(f"[{self.name}] Inference error: {e}")
                time.sleep(0.1)

    def _filter_detections(self, detections):
        if self.target_class_id is None:
            return

        try:
            if not detections.class_id:
                return

            cls_ids = np.array(detections.class_id)
            mask = cls_ids == int(self.target_class_id)
            
            if mask.any():
                detections.class_id = cls_ids[mask].tolist()
                detections.confidence = np.array(detections.confidence)[mask].tolist()
                if hasattr(detections, "xyxy"):
                    detections.xyxy = np.array(detections.xyxy)[mask].tolist()
            else:
                detections.class_id = []
                detections.confidence = []
                if hasattr(detections, "xyxy"):
                    detections.xyxy = []
        except Exception:
            pass

    def _annotate_image(self, pil_img, detections):
        try:
            import supervision as sv
            labels = [
                f"{self.class_name} {conf:.2f}"
                for conf in detections.confidence
            ]
            annotated = pil_img.copy()
            annotated = sv.BoxAnnotator().annotate(annotated, detections)
            annotated = sv.LabelAnnotator().annotate(annotated, detections, labels)
            return annotated
        except ImportError:
            return pil_img
        except Exception:
            return pil_img

    def _save_image(self, pil_img):
        try:
            timestamp = int(time.time() * 1000)
            pil_img.save(os.path.join(self.save_path, f"{self.name}_{timestamp}.jpg"))
        except Exception as e:
            self.node.get_logger().warn(f"Failed to save image: {e}")

    def _publish_result(self, pil_img, original_header):
        # Convert back to BGR for publishing
        annotated_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        if self.publish_compressed:
            msg = CompressedImage()
            msg.header = original_header
            msg.header.stamp = self.node.get_clock().now().to_msg() # Update stamp to processing time? 
            # Usually we want to keep original stamp for sync, but maybe add processing delay info.
            # Let's keep original stamp for synchronization purposes if possible, 
            # but standard ROS practice for processing nodes is often to stamp with 'now'.
            # However, for visual odometry or sync, original stamp is better.
            # Let's keep original stamp but ensure frame_id is correct.
            
            msg.format = "jpeg"
            msg.data = cv2.imencode('.jpg', annotated_cv, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])[1].tobytes()
            self.pub.publish(msg)
        else:
            msg = self.bridge.cv2_to_imgmsg(annotated_cv, encoding="bgr8")
            msg.header = original_header
            self.pub.publish(msg)


class PoleDetectorNode(Node):
    def __init__(self):
        super().__init__("pole_detector")
        
        # Enable multi-threaded callbacks
        self.callback_group = ReentrantCallbackGroup()

        self.declare_parameter(
            "config_file",
            os.path.join(os.path.dirname(__file__), "..", "config", "detector.yaml"),
        )
        cfg_file = self.get_parameter("config_file").get_parameter_value().string_value

        if not os.path.isabs(cfg_file):
            cfg_file = os.path.abspath(cfg_file)

        if not os.path.exists(cfg_file):
            self.get_logger().error(f"Config file not found: {cfg_file}")
            raise RuntimeError("Config missing")

        with open(cfg_file, "r") as f:
            cfg = yaml.safe_load(f)

        model_path = cfg.get("model", {}).get("weights", None)
        
        # Load model
        try:
            from rfdetr import RFDETRBase
            self.get_logger().info("Loading RF-DETR model...")
            if model_path:
                model = RFDETRBase(pretrain_weights=model_path)
            else:
                model = RFDETRBase()
            
            if cfg.get("model", {}).get("optimize", True):
                try:
                    model.optimize_for_inference()
                except Exception:
                    pass
                    
            self.model_wrapper = ModelWrapper(model)
            
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")
            raise

        self.bridge = CvBridge()
        self.workers = {}
        
        # Global settings
        global_mode = cfg.get("mode", "latest")
        target_class_id = cfg.get("target_class_id", 1)
        target_class_name = cfg.get("target_class_name", "pole")
        
        cams = cfg.get("cameras", [])
        for cam_cfg in cams:
            # Apply global defaults if not specified
            if "mode" not in cam_cfg:
                cam_cfg["mode"] = global_mode
            
            # Check if enabled (default true)
            if not cam_cfg.get("enabled", True):
                continue
                
            worker = CameraWorker(
                self,
                cam_cfg,
                self.model_wrapper,
                self.bridge,
                target_class_id=target_class_id,
                class_name=target_class_name,
            )
            self.workers[cam_cfg.get("topic")] = worker

        self.get_logger().info(f"PoleDetectorNode initialized with {len(self.workers)} cameras")

    def destroy_node(self):
        for w in self.workers.values():
            w.stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PoleDetectorNode()
        # Use MultiThreadedExecutor for better concurrency
        executor = rclpy.executors.MultiThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
