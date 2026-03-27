import cv2
import numpy as np

class VisionModule:
    def __init__(self, use_yolo=False):
        """
        Initializes the VisionModule.
        By default, use_yolo is False because a plain green PyBullet sphere 
        might not be recognized by a pre-trained COCO YOLO model.
        However, the YOLO code is provided here as requested.
        """
        self.use_yolo = use_yolo
        self.model = None
        
        if self.use_yolo:
            try:
                from ultralytics import YOLO
                print("Loading YOLOv8 model for tracking...")
                self.model = YOLO("yolov8n.pt")
                # Class 32 is 'sports ball' in COCO dataset
                self.target_classes = [32] 
            except ImportError:
                print("Warning: ultralytics is not installed. Falling back to color detection.")
                self.use_yolo = False

    def detect(self, rgb_image):
        """
        Takes an RGB image (H, W, 3) directly from PyBullet.
        Returns the bounding box (x_center, y_center, width, height) of the detected object,
        or None if not found.
        All coordinates are relative to the image size (0.0 to 1.0).
        """
        # PyBullet image is RGB. Convert to BGR for OpenCV
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        height, width, _ = bgr_image.shape
        
        bbox = None
        
        if self.use_yolo and self.model is not None:
            # Run YOLO
            results = self.model(bgr_image, verbose=False)
            
            best_conf = 0
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    # Optional: filter by class 
                    # cls = int(box.cls[0])
                    # if cls in self.target_classes:
                    
                    conf = float(box.conf[0])
                    if conf > best_conf:
                        best_conf = conf
                        # Get normalized coordinates
                        xywhn = box.xywhn[0].cpu().numpy()
                        bbox = (xywhn[0], xywhn[1], xywhn[2], xywhn[3])
                        
        # Fallback to color detection if YOLO is not finding anything or not used
        if bbox is None:
            # The target sphere in PyBullet was spawned with rgbaColor=[0, 1, 0, 1] (Pure Green)
            # Find green blob in HSV space
            hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
            
            # Green bounds (widened to catch darker/lighter shades under PyBullet lighting)
            lower_green = np.array([30, 20, 20])
            upper_green = np.array([90, 255, 255])
            
            mask = cv2.inRange(hsv, lower_green, upper_green)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Find largest contour
                c = max(contours, key=cv2.contourArea)
                
                if cv2.contourArea(c) > 10:
                    x, y, w, h = cv2.boundingRect(c)
                    # Convert to normalized xywh (center x, center y, width, height)
                    x_center = (x + w/2) / width
                    y_center = (y + h/2) / height
                    n_w = w / width
                    n_h = h / height
                    bbox = (x_center, y_center, n_w, n_h)
                    
        return bbox, bgr_image
