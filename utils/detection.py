import cv2
import numpy as np
import os

class ObjectDetector:
    def __init__(self):
        self.model = None
        self.is_mock = False
        
        # Define model paths
        self.models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.model_path = os.path.join(self.models_dir, "yolov8n.pt")
        
        # Try to import and load YOLOv8
        try:
            from ultralytics import YOLO
            # If the model doesn't exist, it will download it automatically to the current directory,
            # but we force it to load and save to the models/ folder
            self.model = YOLO(self.model_path)
            print("YOLOv8 initialized successfully.")
        except Exception as e:
            print(f"YOLOv8 initialization failed ({e}). Falling back to simulation mode.")
            self.is_mock = True

    def process_frame(self, frame, simulation_triggers=None):
        """
        Processes a BGR image frame for object detection.
        Args:
            frame: ndarray (BGR image)
            simulation_triggers: dict (for mock testing when in simulation mode)
        Returns:
            dict: {
                'people_count': int,
                'phone_detected': bool,
                'suspicious_objects': list of str,
                'annotated_frame': ndarray,
                'detections': list of dict
            }
        """
        h, w, c = frame.shape
        annotated = frame.copy()
        
        result_data = {
            'people_count': 1,  # Default to 1 (candidate)
            'phone_detected': False,
            'suspicious_objects': [],
            'annotated_frame': annotated,
            'detections': []
        }

        # If in Mock Mode (either forced or because YOLO failed to load)
        if self.is_mock or (simulation_triggers and simulation_triggers.get("force_simulation", False)):
            self._process_mock(annotated, result_data, simulation_triggers)
            return result_data

        try:
            # Run inference (stream=True for memory efficiency, verbose=False to keep logs clean)
            results = self.model(frame, verbose=False)
            
            people_count = 0
            phone_detected = False
            suspicious_objects = []
            detections = []
            
            # YOLOv8 returns a list of Results objects
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    # Get class ID, confidence, and coords
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].cpu().numpy()
                    
                    label = self.model.names[cls_id]
                    print(f"Detected: {label} | Confidence: {conf}")
                    
                    # We are only interested in person (0), cell phone (67), laptop (63), book (73), remote (65)
                    # Let's filter detections above 0.35 confidence
                    if conf > 0.25:
                        x1, y1, x2, y2 = map(int, xyxy)
                        
                        # Neon style box colors:
                        # Cyan (#00f2fe) for people, Red (#ff007f) for phone, Yellow (#ffe259) for others
                        if label == "person":
                            people_count += 1
                            color = (254, 242, 0) # BGR Cyan
                        elif label == "cell phone":
                            phone_detected = True
                            color = (127, 0, 255) # BGR Red-Neon
                        elif label in ["laptop", "book", "backpack", "handbag", "remote"]:
                            suspicious_objects.append(label)
                            color = (89, 226, 255) # BGR Neon Yellow
                        else:
                            # Skip drawing other classes to keep the UI clean
                            continue
                        
                        detections.append({
                            'label': label,
                            'confidence': conf,
                            'box': (x1, y1, x2, y2)
                        })
                        
                        # Custom glowing bounding box
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        # Shadow/glow effect
                        cv2.rectangle(annotated, (x1-1, y1-1), (x2+1, y2+1), (color[0], color[1], color[2]), 1)
                        
                        # Label text with neon background card
                        lbl_text = f"{label.upper()} {conf:.2f}"
                        (lbl_w, lbl_h), baseline = cv2.getTextSize(lbl_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                        cv2.rectangle(annotated, (x1, y1 - lbl_h - 6), (x1 + lbl_w + 6), color, -1)
                        cv2.putText(annotated, lbl_text, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            
            result_data['people_count'] = people_count
            result_data['phone_detected'] = phone_detected
            result_data['suspicious_objects'] = list(set(suspicious_objects))
            result_data['detections'] = detections
            result_data['annotated_frame'] = annotated

        except Exception as e:
            print(f"YOLOv8 run failed ({e}). Defaulting to mock frames.")
            self._process_mock(annotated, result_data, simulation_triggers)

        return result_data

    def _process_mock(self, annotated, result_data, simulation_triggers):
        """Generates realistic mockup detections on the frame based on UI flags."""
        h, w, c = annotated.shape
        
        # If no simulation triggers are set, default to a normal single focused person
        if not simulation_triggers:
            simulation_triggers = {}

        # 1. Candidate Person bounding box
        if simulation_triggers.get("face_missing", False):
            result_data['people_count'] = 0
            # Draw overlay indicating "FACE/PERSON MISSING"
            cv2.putText(annotated, "NO CANDIDATE DETECTED", (int(w/2) - 150, int(h/2)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        else:
            # Draw standard candidate frame
            px1, py1, px2, py2 = int(w * 0.2), int(h * 0.15), int(w * 0.8), int(h * 0.95)
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (254, 242, 0), 2)  # Cyan
            cv2.putText(annotated, "CANDIDATE 0.94", (px1 + 5, py1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (254, 242, 0), 1, cv2.LINE_AA)
            
            # If multiple faces simulation is active, draw a second person in background
            if simulation_triggers.get("multiple_faces", False):
                result_data['people_count'] = 2
                bx1, by1, bx2, by2 = int(w * 0.05), int(h * 0.3), int(w * 0.35), int(h * 0.8)
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (254, 242, 0), 2)
                cv2.putText(annotated, "PERSON_BG 0.72", (bx1 + 5, by1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (254, 242, 0), 1, cv2.LINE_AA)
            else:
                result_data['people_count'] = 1

            # If phone is simulated
            if simulation_triggers.get("phone_detected", False):
                result_data['phone_detected'] = True
                # Draw phone near candidate's hands
                phx1, phy1, phx2, phy2 = int(w * 0.65), int(h * 0.65), int(w * 0.78), int(h * 0.9)
                cv2.rectangle(annotated, (phx1, phy1), (phx2, phy2), (127, 0, 255), 2)  # Neon red/pink
                cv2.putText(annotated, "CELL PHONE 0.89", (phx1 + 5, phy1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (127, 0, 255), 1, cv2.LINE_AA)
                
            # If books or laptops are simulated
            if simulation_triggers.get("suspicious_objects", False):
                result_data['suspicious_objects'] = ["book"]
                # Draw book bounding box
                bkx1, bky1, bkx2, bky2 = int(w * 0.25), int(h * 0.75), int(w * 0.5), int(h * 0.95)
                cv2.rectangle(annotated, (bkx1, bky1), (bkx2, bky2), (89, 226, 255), 2)  # Neon Yellow
                cv2.putText(annotated, "SUSPICIOUS OBJECT: BOOK 0.81", (bkx1 + 5, bky1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (89, 226, 255), 1, cv2.LINE_AA)
                
        result_data['annotated_frame'] = annotated
