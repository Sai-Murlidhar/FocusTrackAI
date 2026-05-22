import os
import pickle
import numpy as np
import psutil
import time

from sklearn.ensemble import RandomForestClassifier


# =========================================================
# MODELS DIRECTORY
# =========================================================

MODELS_DIR = os.path.join(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    ),
    "models"
)

os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODELS_DIR,
    "behavior_rf.pkl"
)


# =========================================================
# SYNTHETIC DATA GENERATION
# =========================================================

def generate_synthetic_data(num_samples=1000):

    np.random.seed(42)

    X = []
    y = []

    # -----------------------------------------------------
    # NORMAL CASES
    # -----------------------------------------------------

    for _ in range(int(num_samples * 0.4)):

        yaw = np.random.uniform(-10.0, 10.0)
        pitch = np.random.uniform(-10.0, 10.0)
        roll = np.random.uniform(-10.0, 10.0)

        gaze_x = np.random.uniform(-0.12, 0.12)
        gaze_y = np.random.uniform(-0.12, 0.12)

        blink = np.random.choice(
            [0, 1],
            p=[0.97, 0.03]
        )

        people = 1
        phone = 0
        suspicious = 0

        X.append([
            yaw,
            pitch,
            roll,
            gaze_x,
            gaze_y,
            blink,
            people,
            phone,
            suspicious
        ])

        y.append(0)

    # -----------------------------------------------------
    # DISTRACTED CASES
    # -----------------------------------------------------

    for _ in range(int(num_samples * 0.25)):

        yaw = np.random.uniform(-35.0, 35.0)

        pitch = np.random.uniform(-25.0, 25.0)

        roll = np.random.uniform(-15.0, 15.0)

        gaze_x = np.random.uniform(-0.4, 0.4)

        gaze_y = np.random.uniform(-0.25, 0.25)

        blink = np.random.choice(
            [0, 1],
            p=[0.95, 0.05]
        )

        people = 1
        phone = 0
        suspicious = 0

        X.append([
            yaw,
            pitch,
            roll,
            gaze_x,
            gaze_y,
            blink,
            people,
            phone,
            suspicious
        ])

        y.append(1)

    # -----------------------------------------------------
    # SUSPICIOUS CASES
    # -----------------------------------------------------

    for _ in range(int(num_samples * 0.2)):

        yaw = np.random.uniform(-25.0, 25.0)

        pitch = np.random.uniform(-25.0, 25.0)

        roll = np.random.uniform(-25.0, 25.0)

        gaze_x = np.random.uniform(-0.3, 0.3)

        gaze_y = np.random.uniform(-0.3, 0.3)

        blink = 0

        people = np.random.choice(
            [0, 2, 3],
            p=[0.3, 0.6, 0.1]
        )

        phone = 0

        suspicious = 0

        X.append([
            yaw,
            pitch,
            roll,
            gaze_x,
            gaze_y,
            blink,
            people,
            phone,
            suspicious
        ])

        y.append(2)

    # -----------------------------------------------------
    # HIGH RISK CASES
    # -----------------------------------------------------

    for _ in range(int(num_samples * 0.15)):

        yaw = np.random.uniform(-30.0, 30.0)

        pitch = np.random.uniform(-30.0, 30.0)

        roll = np.random.uniform(-20.0, 20.0)

        gaze_x = np.random.uniform(-0.4, 0.4)

        gaze_y = np.random.uniform(-0.4, 0.4)

        blink = 0

        people = np.random.choice(
            [1, 2],
            p=[0.8, 0.2]
        )

        phone = np.random.choice(
            [0, 1],
            p=[0.3, 0.7]
        )

        suspicious = np.random.randint(0, 3)

        X.append([
            yaw,
            pitch,
            roll,
            gaze_x,
            gaze_y,
            blink,
            people,
            phone,
            suspicious
        ])

        y.append(3)

    return np.array(X), np.array(y)


# =========================================================
# MODEL TRAINING
# =========================================================

def train_behavior_model():

    print("Training AI behavior model...")

    X, y = generate_synthetic_data()

    model = RandomForestClassifier(
        n_estimators=50,
        random_state=42,
        max_depth=8
    )

    model.fit(X, y)

    with open(MODEL_PATH, "wb") as f:

        pickle.dump(model, f)

    print("Model saved successfully")

    return model


# =========================================================
# LOAD MODEL
# =========================================================

def get_behavior_model():

    if os.path.exists(MODEL_PATH):

        try:

            with open(MODEL_PATH, "rb") as f:

                return pickle.load(f)

        except:

            return train_behavior_model()

    else:

        return train_behavior_model()


# =========================================================
# ANALYTICS MANAGER
# =========================================================

class AnalyticsManager:

    def __init__(self):

        self.model = get_behavior_model()

        self.focus_history = []

        self.fps_history = []

        self.prev_time = time.time()

        self.looking_away_start = None

        self.face_missing_start = None

    # =====================================================
    # HYBRID AI RISK ENGINE
    # =====================================================

    def calculate_risk(
        self,
        tracking_data,
        detection_data
    ):

        risk_score = 0

        events = []

        # -------------------------------------------------
        # PHONE DETECTION
        # -------------------------------------------------

        if detection_data["phone_detected"]:

            risk_score += 40

            events.append(
                "Cell phone detected"
            )

        # -------------------------------------------------
        # MULTIPLE PEOPLE
        # -------------------------------------------------

        if detection_data["people_count"] > 1:

            risk_score += 50

            events.append(
                "Multiple people detected"
            )

        # -------------------------------------------------
        # FACE MISSING
        # -------------------------------------------------

        if not tracking_data["face_detected"]:

            if self.face_missing_start is None:

                self.face_missing_start = time.time()

            missing_duration = (
                time.time()
                - self.face_missing_start
            )

            if missing_duration > 3:

                risk_score += 30

                events.append(
                    f"Face missing for {int(missing_duration)} sec"
                )

        else:

            self.face_missing_start = None

        # -------------------------------------------------
        # LOOKING AWAY
        # -------------------------------------------------

        gaze = tracking_data["gaze_direction"]

        if gaze != "Center":

            if self.looking_away_start is None:

                self.looking_away_start = time.time()

            away_duration = (
                time.time()
                - self.looking_away_start
            )

            if away_duration > 5:

                risk_score += 15

                events.append(
                    f"Looking away for {int(away_duration)} sec"
                )

        else:

            self.looking_away_start = None

        # -------------------------------------------------
        # ML MODEL CONFIDENCE
        # -------------------------------------------------

        features = [
            tracking_data['yaw'],
            tracking_data['pitch'],
            tracking_data['roll'],
            tracking_data['gaze_x_offset'],
            tracking_data['gaze_y_offset'],
            1 if tracking_data['blink_detected'] else 0,
            detection_data['people_count'],
            1 if detection_data['phone_detected'] else 0,
            len(detection_data['suspicious_objects'])
        ]

        features_arr = np.array([features])

        probs = self.model.predict_proba(
            features_arr
        )[0]

        ml_confidence = float(
            np.max(probs)
        )

        # -------------------------------------------------
        # FINAL STATUS
        # -------------------------------------------------

        if risk_score < 20:

            state = "Normal"

        elif risk_score < 50:

            state = "Suspicious"

        else:

            state = "High Risk"

        return (
            state,
            risk_score,
            ml_confidence,
            events
        )

    # =====================================================
    # FOCUS SCORE
    # =====================================================

    def calculate_focus_score(
        self,
        risk_score
    ):

        focus = max(
            0,
            100 - risk_score
        )

        return round(focus, 1)

    # =====================================================
    # FPS CALCULATION
    # =====================================================

    def calculate_fps(self):

        curr_time = time.time()

        diff = curr_time - self.prev_time

        self.prev_time = curr_time

        fps = 1.0 / diff if diff > 0 else 30.0

        self.fps_history.append(fps)

        if len(self.fps_history) > 30:

            self.fps_history.pop(0)

        return int(
            sum(self.fps_history)
            / len(self.fps_history)
        )

    # =====================================================
    # SYSTEM DIAGNOSTICS
    # =====================================================

    @staticmethod
    def get_system_diagnostics():

        cpu = psutil.cpu_percent()

        memory = psutil.virtual_memory().percent

        if cpu > 90 or memory > 90:

            status = "CRITICAL"

        elif cpu > 75 or memory > 75:

            status = "WARNING"

        else:

            status = "OPTIMAL"

        return {
            "cpu_usage": cpu,
            "memory_usage": memory,
            "health_status": status
        }
# import os
# import pickle
# import numpy as np
# import psutil
# import time
# from sklearn.ensemble import RandomForestClassifier

# # Define models path
# MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
# os.makedirs(MODELS_DIR, exist_ok=True)
# MODEL_PATH = os.path.join(MODELS_DIR, "behavior_rf.pkl")

# # Behavior Class Names
# BEHAVIOR_CLASSES = {
#     0: "Focused",
#     1: "Distracted",
#     2: "Suspicious",
#     3: "Malpractice"
# }

# # Feature indices:
# # 0: yaw, 1: pitch, 2: roll, 3: gaze_x, 4: gaze_y, 5: blink_detected (0/1), 6: people_count, 7: phone_detected (0/1), 8: susp_obj_count

# def generate_synthetic_data(num_samples=1000):
#     """Generates synthetic dataset for remote proctoring classification."""
#     np.random.seed(42)
#     X = []
#     y = []

#     # 1. Focused Cases (Label 0)
#     for _ in range(int(num_samples * 0.4)):
#         yaw = np.random.uniform(-10.0, 10.0)
#         pitch = np.random.uniform(-10.0, 10.0)
#         roll = np.random.uniform(-10.0, 10.0)
#         gaze_x = np.random.uniform(-0.12, 0.12)
#         gaze_y = np.random.uniform(-0.12, 0.12)
#         blink = np.random.choice([0, 1], p=[0.97, 0.03])
#         people = 1
#         phone = 0
#         susp = 0
#         X.append([yaw, pitch, roll, gaze_x, gaze_y, blink, people, phone, susp])
#         y.append(0)

#     # 2. Distracted Cases (Label 1)
#     for _ in range(int(num_samples * 0.25)):
#         # Looking away (large yaw or pitch or gaze offset)
#         if np.random.rand() > 0.5:
#             yaw = np.random.choice([np.random.uniform(-35.0, -15.0), np.random.uniform(15.0, 35.0)])
#             pitch = np.random.uniform(-10.0, 10.0)
#         else:
#             yaw = np.random.uniform(-10.0, 10.0)
#             pitch = np.random.choice([np.random.uniform(-30.0, -15.0), np.random.uniform(15.0, 30.0)])
        
#         roll = np.random.uniform(-15.0, 15.0)
#         gaze_x = np.random.choice([np.random.uniform(-0.4, -0.16), np.random.uniform(0.16, 0.4)])
#         gaze_y = np.random.uniform(-0.25, 0.25)
#         blink = np.random.choice([0, 1], p=[0.95, 0.05])
#         people = 1
#         phone = 0
#         susp = 0
#         X.append([yaw, pitch, roll, gaze_x, gaze_y, blink, people, phone, susp])
#         y.append(1)

#     # 3. Suspicious Cases (Label 2)
#     for _ in range(int(num_samples * 0.2)):
#         # Multiple people or missing face
#         people = np.random.choice([0, 2, 3], p=[0.3, 0.6, 0.1])
#         yaw = np.random.uniform(-25.0, 25.0)
#         pitch = np.random.uniform(-25.0, 25.0)
#         roll = np.random.uniform(-25.0, 25.0)
#         gaze_x = np.random.uniform(-0.3, 0.3)
#         gaze_y = np.random.uniform(-0.3, 0.3)
#         blink = 0
#         phone = 0
#         susp = 0
#         X.append([yaw, pitch, roll, gaze_x, gaze_y, blink, people, phone, susp])
#         y.append(2)

#     # 4. Malpractice Cases (Label 3)
#     for _ in range(int(num_samples * 0.15)):
#         # Phone detected or other suspicious items
#         phone = np.random.choice([0, 1], p=[0.3, 0.7])
#         susp = 0 if phone == 1 else np.random.randint(1, 3)
        
#         yaw = np.random.uniform(-30.0, 30.0)
#         pitch = np.random.uniform(-30.0, 30.0)
#         roll = np.random.uniform(-20.0, 20.0)
#         gaze_x = np.random.uniform(-0.4, 0.4)
#         gaze_y = np.random.uniform(-0.4, 0.4)
#         blink = 0
#         people = np.random.choice([1, 2], p=[0.8, 0.2])
#         X.append([yaw, pitch, roll, gaze_x, gaze_y, blink, people, phone, susp])
#         y.append(3)

#     return np.array(X), np.array(y)

# def train_behavior_model():
#     """Trains a Random Forest classifier using synthetic data and saves it to disk."""
#     print("Training RandomForest behavior model...")
#     X, y = generate_synthetic_data()
    
#     # Initialize Random Forest
#     rf = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=8)
#     rf.fit(X, y)
    
#     # Save the model
#     with open(MODEL_PATH, 'wb') as f:
#         pickle.dump(rf, f)
#     print(f"Model saved to {MODEL_PATH}")
#     return rf

# def get_behavior_model():
#     """Retrieves the trained behavior model, training it if necessary."""
#     if os.path.exists(MODEL_PATH):
#         try:
#             with open(MODEL_PATH, 'rb') as f:
#                 return pickle.load(f)
#         except Exception:
#             return train_behavior_model()
#     else:
#         return train_behavior_model()

# class AnalyticsManager:
#     def __init__(self):
#         self.model = get_behavior_model()
#         self.focus_history = []
#         self.fps_history = []
#         self.prev_time = time.time()
#         self.looking_away_start = None
#         self.face_missing_start = None
        
        

#     # def classify_behavior(self, tracking_data, detection_data):
#     #     """
#     #     Classifies current state using RandomForest.
#     #     Args:
#     #         tracking_data: dict from tracking.py
#     #         detection_data: dict from detection.py
#     #     Returns:
#     #         str: Classification ("Focused", "Distracted", "Suspicious", "Malpractice")
#     #         float: Classifier confidence score
#     #     """
#     #     # Construct feature vector
#     #     features = [
#     #         tracking_data['yaw'],
#     #         tracking_data['pitch'],
#     #         tracking_data['roll'],
#     #         tracking_data['gaze_x_offset'],
#     #         tracking_data['gaze_y_offset'],
#     #         1 if tracking_data['blink_detected'] else 0,
#     #         detection_data['people_count'],
#     #         1 if detection_data['phone_detected'] else 0,
#     #         len(detection_data['suspicious_objects'])
#     #     ]
        
#     #     features_arr = np.array([features])
        
#     #     # Predict probability
#     #     probs = self.model.predict_proba(features_arr)[0]
#     #     class_idx = np.argmax(probs)
#     #     confidence = float(probs[class_idx])
        
#     #     return BEHAVIOR_CLASSES[class_idx], confidence

#     def calculate_metrics(self, current_state, violations_count, elapsed_time):
#         """
#         Calculates running stats: Focus Score, Risk Score, and System Health.
#         """
#         # 1. Focus score based on history
#         # Define weights for current state
#         weights = {
#             "Focused": 100.0,
#             "Distracted": 60.0,
#             "Suspicious": 20.0,
#             "Malpractice": 0.0
#         }
        
#         current_focus = weights.get(current_state, 100.0)
#         self.focus_history.append(current_focus)
#         if len(self.focus_history) > 100:  # Keep window of 100 steps
#             self.focus_history.pop(0)
            
#         focus_score = sum(self.focus_history) / len(self.focus_history)

#         # 2. Risk score: base calculation on cumulative violations and current state severity
#         # Risk starts at 0% and climbs. If no violation is happening, it slowly decays.
#         base_risk = 0.0
#         if current_state == "Malpractice":
#             base_risk += 45.0
#         elif current_state == "Suspicious":
#             base_risk += 25.0
#         elif current_state == "Distracted":
#             base_risk += 10.0
            
#         # Add violation counts weight
#         violation_weight = min(violations_count * 12.0, 55.0)
#         risk_score = min(base_risk + violation_weight, 100.0)

#         return round(focus_score, 1), round(risk_score, 1)

#     def calculate_fps(self):
#         """Computes average FPS."""
#         curr_time = time.time()
#         diff = curr_time - self.prev_time
#         self.prev_time = curr_time
        
#         fps = 1.0 / diff if diff > 0 else 30.0
#         self.fps_history.append(fps)
#         if len(self.fps_history) > 30:
#             self.fps_history.pop(0)
            
#         return int(sum(self.fps_history) / len(self.fps_history))

#     @staticmethod
#     def get_system_diagnostics():
#         """Returns CPU usage, Memory usage, and system health status."""
#         cpu = psutil.cpu_percent()
#         memory = psutil.virtual_memory().percent
        
#         # System health status
#         if cpu > 90 or memory > 90:
#             status = "CRITICAL"
#         elif cpu > 75 or memory > 75:
#             status = "WARNING"
#         else:
#             status = "OPTIMAL"
            
#         return {
#             'cpu_usage': cpu,
#             'memory_usage': memory,
#             'health_status': status
#         }
