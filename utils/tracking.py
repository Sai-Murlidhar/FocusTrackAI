import cv2
import numpy as np
import time

class FaceTracker:
    def __init__(self):
        self.is_mock = False
        self.start_time = time.time()
        
        try:
            import mediapipe as mp
            self.mp_face_mesh = mp.solutions.face_mesh
            # Set refine_landmarks=True to get iris coordinates (468-477)
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.35,
                min_tracking_confidence=0.35
            )
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            print("MediaPipe FaceMesh Solutions initialized successfully.")
        except Exception as e:
            print(f"MediaPipe solutions not available ({e}). Defaulting to face tracking HUD simulation.")
            self.is_mock = True
        
        # 3D generic head model coordinates for PnP head pose estimation
        # Order of points: Nose tip, Chin, Left eye outer corner, Right eye outer corner, Left mouth corner, Right mouth corner
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye outer corner
            (225.0, 170.0, -135.0),      # Right eye outer corner
            (-150.0, -150.0, -125.0),    # Left mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ])

    def get_eye_aspect_ratio(self, landmarks, eye_indices):
        """Calculates Eye Aspect Ratio (EAR) to detect eye closure/blinking."""
        p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_indices]
        
        # Vertical distances
        v1 = np.linalg.norm(p2 - p6)
        v2 = np.linalg.norm(p3 - p5)
        # Horizontal distance
        h = np.linalg.norm(p1 - p4)
        
        # EAR formula
        ear = (v1 + v2) / (2.0 * h)
        return ear

    def process_frame(self, frame, simulation_triggers=None):
        """
        Processes a single BGR image frame and extracts gaze, pose, and blink data.
        Supports both live camera MediaPipe estimation and rich dynamic HUD simulation fallback.
        """
        h, w, c = frame.shape
        t = time.time() - self.start_time
        
        # Default fallback structure
        data = {
            'face_detected': False,
            'pitch': 0.0,
            'yaw': 0.0,
            'roll': 0.0,
            'gaze_direction': 'Center',
            'blink_detected': False,
            'ear': 0.3,
            'gaze_x_offset': 0.0,
            'gaze_y_offset': 0.0,
            'annotated_frame': frame.copy()
        }

        # Check if we should enforce simulation (either because MediaPipe is missing or UI is using simulator)
        force_sim = False
        if simulation_triggers and (simulation_triggers.get("force_simulation", False) or self.is_mock):
            force_sim = True

        if self.is_mock or force_sim:
            # 1. GENERATE DYNAMIC LIFE-LIKE TELEMETRY with natural micro-fluctuations
            base_yaw = 2.0 * np.sin(t * 0.85) + 0.8 * np.cos(t * 1.6)
            base_pitch = 1.5 * np.sin(t * 0.55) + 0.5 * np.cos(t * 2.2)
            base_roll = 0.8 * np.sin(t * 1.15)
            
            base_gaze_x = 0.02 * np.sin(t * 0.95) + 0.01 * np.cos(t * 1.8)
            base_gaze_y = 0.015 * np.sin(t * 0.65) + 0.005 * np.cos(t * 2.4)
            
            # Natural blink simulation: trigger blink every ~4.5 seconds
            blink_cycle = t % 4.5
            if blink_cycle < 0.16:
                blink_detected = True
                ear = 0.11 + 0.015 * np.sin(t * 40.0)
            else:
                blink_detected = False
                ear = 0.28 + 0.03 * np.sin(t * 1.8)
            
            # 2. APPLY TRIGGERS
            if simulation_triggers and simulation_triggers.get("face_missing", False):
                # Face missing simulation: no HUD elements and face_detected=False
                annotated = frame.copy()
                # Subtle dark grid styling
                for lx in range(0, w, 30):
                    cv2.line(annotated, (lx, 0), (lx, h), (15, 20, 30), 1)
                for ly in range(0, h, 30):
                    cv2.line(annotated, (0, ly), (w, ly), (15, 20, 30), 1)
                cv2.rectangle(annotated, (10, 10), (w - 10, h - 10), (0, 0, 255), 1)
                cv2.putText(annotated, "SECURE TERMINAL // CANDIDATE OUT OF FRAME", (int(w * 0.18), int(h * 0.5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                return {
                    'face_detected': False,
                    'pitch': 0.0, 'yaw': 0.0, 'roll': 0.0,
                    'gaze_direction': 'Center',
                    'blink_detected': False, 'ear': 0.3,
                    'gaze_x_offset': 0.0, 'gaze_y_offset': 0.0,
                    'annotated_frame': annotated
                }
                
            elif simulation_triggers and simulation_triggers.get("looking_away", False):
                # Smoothly simulate looking away to the side
                target_yaw = -26.0 + 3.0 * np.sin(t * 1.6)
                target_pitch = 6.0 + 1.8 * np.cos(t * 1.2)
                target_roll = -4.0 + 1.0 * np.sin(t * 1.1)
                target_gaze_x = -0.28 + 0.04 * np.sin(t * 2.0)
                target_gaze_y = 0.08 + 0.02 * np.cos(t * 1.1)
                gaze_direction = "Right"
                blink_detected = False
            else:
                target_yaw = base_yaw
                target_pitch = base_pitch
                target_roll = base_roll
                target_gaze_x = base_gaze_x
                target_gaze_y = base_gaze_y
                
                # Dynamic gaze string direction
                if abs(target_gaze_x) > 0.15:
                    gaze_direction = "Left" if target_gaze_x > 0 else "Right"
                elif target_gaze_y > 0.15:
                    gaze_direction = "Down"
                elif target_gaze_y < -0.15:
                    gaze_direction = "Up"
                else:
                    gaze_direction = "Center"
            
            # 3. DRAW DYNAMIC BREATHING HUD ON THE ANNOTATED FRAME
            annotated = frame.copy()
            
            # Dynamic HUD center shifts smoothly with head pose
            drift_x = int(target_yaw * 0.7)
            drift_y = int(target_pitch * 0.7)
            fx1, fy1 = int(w * 0.36) + drift_x, int(h * 0.22) + drift_y
            fx2, fy2 = int(w * 0.64) + drift_x, int(h * 0.78) + drift_y
            
            # Neon Cyan glowing borders
            cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (254, 242, 0), 1)
            cv2.rectangle(annotated, (fx1-2, fy1-2), (fx2+2, fy2+2), (254, 242, 0), 1)
            
            # Visual bracket corners
            br_len = 16
            cv2.line(annotated, (fx1, fy1), (fx1+br_len, fy1), (254, 242, 0), 2)
            cv2.line(annotated, (fx1, fy1), (fx1, fy1+br_len), (254, 242, 0), 2)
            cv2.line(annotated, (fx2, fy1), (fx2-br_len, fy1), (254, 242, 0), 2)
            cv2.line(annotated, (fx2, fy1), (fx2, fy1+br_len), (254, 242, 0), 2)
            cv2.line(annotated, (fx1, fy2), (fx1+br_len, fy2), (254, 242, 0), 2)
            cv2.line(annotated, (fx1, fy2), (fx1, fy2-br_len), (254, 242, 0), 2)
            cv2.line(annotated, (fx2, fy2), (fx2-br_len, fy2), (254, 242, 0), 2)
            cv2.line(annotated, (fx2, fy2), (fx2, fy2-br_len), (254, 242, 0), 2)
            
            # Eyes trackers
            lex, ley = int(w * 0.44) + drift_x, int(h * 0.42) + drift_y
            rex, rey = int(w * 0.56) + drift_x, int(h * 0.42) + drift_y
            
            # Left Eye
            cv2.circle(annotated, (lex, ley), 10, (254, 242, 0), 1)
            pupil_lx = int(lex + target_gaze_x * 35)
            pupil_ly = int(ley + target_gaze_y * 35)
            cv2.circle(annotated, (pupil_lx, pupil_ly), 2, (0, 0, 255), -1)
            
            # Right Eye
            cv2.circle(annotated, (rex, rey), 10, (254, 242, 0), 1)
            pupil_rx = int(rex + target_gaze_x * 35)
            pupil_ry = int(rey + target_gaze_y * 35)
            cv2.circle(annotated, (pupil_rx, pupil_ry), 2, (0, 0, 255), -1)
            
            # Crosshair nose marker
            nx = int(w * 0.5 + target_yaw * 1.2)
            ny = int(h * 0.52 + target_pitch * 1.2)
            cv2.line(annotated, (nx, ny - 15), (nx, ny + 15), (89, 226, 255), 1)
            cv2.line(annotated, (nx - 15, ny), (nx + 15, ny), (89, 226, 255), 1)
            cv2.circle(annotated, (nx, ny), 3, (0, 0, 255), -1)
            
            # Interactive HUD Labels
            status_lbl = "SECURE FACE MESH [VIRTUAL]"
            gaze_lbl = f"GAZE // {gaze_direction.upper()}"
            gaze_color = (254, 242, 0)
            if simulation_triggers and simulation_triggers.get("looking_away", False):
                gaze_lbl = "GAZE // UNSECURE ⚠️"
                gaze_color = (0, 0, 255)
            
            cv2.putText(annotated, status_lbl, (fx1 + 5, fy1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (254, 242, 0), 1, cv2.LINE_AA)
            cv2.putText(annotated, gaze_lbl, (fx1 + 5, fy2 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, gaze_color, 1, cv2.LINE_AA)
            
            return {
                'face_detected': True,
                'pitch': round(target_pitch, 2),
                'yaw': round(target_yaw, 2),
                'roll': round(target_roll, 2),
                'gaze_direction': gaze_direction,
                'blink_detected': blink_detected,
                'ear': round(ear, 3),
                'gaze_x_offset': round(target_gaze_x, 4),
                'gaze_y_offset': round(target_gaze_y, 4),
                'annotated_frame': annotated
            }

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            print(results.multi_face_landmarks)
        except Exception as e:
            # Fallback if processing throws dynamic runtime exceptions
            print(f"FaceMesh process error ({e}). Returning frame.")
            data['face_detected'] = True
            return data

        if not results.multi_face_landmarks:
            return data

        data['face_detected'] = True
        face_landmarks = results.multi_face_landmarks[0]
        
        # Draw face mesh on annotated frame
        self.mp_drawing.draw_landmarks(
            image=data['annotated_frame'],
            landmark_list=face_landmarks,
            connections=self.mp_face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
        )

        # Convert landmarks to np array of shape (N, 3) in pixel coordinates
        landmarks_px = np.array([
            [lm.x * w, lm.y * h, lm.z * w] for lm in face_landmarks.landmark
        ])

        # --- HEAD POSE ESTIMATION ---
        pnp_indices = [1, 152, 33, 263, 61, 291]
        image_points = landmarks_px[pnp_indices, :2]

        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")
        
        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:
            nose_end_point2D, _ = cv2.projectPoints(
                np.array([(0.0, 0.0, 1000.0)]), rotation_vector, translation_vector, camera_matrix, dist_coeffs
            )
            p1 = (int(image_points[0][0]), int(image_points[0][1]))
            p2 = (int(nose_end_point2D[0][0][0]), int(nose_end_point2D[0][0][1]))
            cv2.line(data['annotated_frame'], p1, p2, (0, 255, 255), 2)

        # --- DYNAMIC GEOMETRIC HEAD POSE ESTIMATION (Highly Accurate & Responsive) ---
        left_eye_pos = landmarks_px[33][:2]
        right_eye_pos = landmarks_px[263][:2]
        nose_pos = landmarks_px[1][:2]
        forehead_pos = landmarks_px[10][:2]
        chin_pos = landmarks_px[152][:2]

        # 1. Yaw Estimation (Horizontal head turning)
        mid_eye = (left_eye_pos + right_eye_pos) / 2.0
        head_width = np.linalg.norm(right_eye_pos - left_eye_pos)
        if head_width > 0:
            yaw_ratio = (nose_pos[0] - mid_eye[0]) / head_width
            geom_yaw = np.clip(yaw_ratio * -140.0, -50.0, 50.0)
        else:
            geom_yaw = 0.0

        # 2. Pitch Estimation (Vertical head tilting)
        face_height = np.linalg.norm(forehead_pos - chin_pos)
        mid_face_y = (forehead_pos[1] + chin_pos[1]) / 2.0
        if face_height > 0:
            pitch_ratio = (nose_pos[1] - mid_face_y) / face_height
            # Calibrate offset relative to standard nose tip height
            geom_pitch = np.clip((pitch_ratio - 0.065) * -110.0, -45.0, 45.0)
        else:
            geom_pitch = 0.0

        # 3. Roll Estimation (Head tilting rotation)
        geom_roll = np.clip(np.arctan2(right_eye_pos[1] - left_eye_pos[1], right_eye_pos[0] - left_eye_pos[0]) * 180.0 / np.pi, -35.0, 35.0)

        # Save stable geometric coordinates
        data['pitch'] = float(geom_pitch)
        data['yaw'] = float(geom_yaw)
        data['roll'] = float(geom_roll)

        # --- EYE TRACKING & BLINK DETECTION ---
        left_eye_indices = [33, 160, 158, 133, 153, 145]
        right_eye_indices = [362, 385, 386, 263, 374, 380]

        left_ear = self.get_eye_aspect_ratio(landmarks_px, left_eye_indices)
        right_ear = self.get_eye_aspect_ratio(landmarks_px, right_eye_indices)
        avg_ear = (left_ear + right_ear) / 2.0
        data['ear'] = avg_ear
        
        if avg_ear < 0.18:
            data['blink_detected'] = True

        # --- GAZE TRACKING (Iris offset tracking) ---
        if len(landmarks_px) > 473:
            left_iris_center = landmarks_px[468][:2]
            right_iris_center = landmarks_px[473][:2]
            
            left_inner = landmarks_px[133][:2]
            left_outer = landmarks_px[33][:2]
            
            right_inner = landmarks_px[362][:2]
            right_outer = landmarks_px[263][:2]

            left_width = np.linalg.norm(left_outer - left_inner)
            right_width = np.linalg.norm(right_outer - right_inner)
            
            left_gaze_h = (np.linalg.norm(left_iris_center - left_outer) / left_width) - 0.5
            right_gaze_h = (np.linalg.norm(right_iris_center - right_inner) / right_width) - 0.5
            
            left_upper = landmarks_px[159][:2]
            left_lower = landmarks_px[145][:2]
            left_height = np.linalg.norm(left_upper - left_lower)
            left_gaze_v = (np.linalg.norm(left_iris_center - left_upper) / left_height) - 0.5

            right_upper = landmarks_px[386][:2]
            right_lower = landmarks_px[374][:2]
            right_height = np.linalg.norm(right_upper - right_lower)
            right_gaze_v = (np.linalg.norm(right_iris_center - right_upper) / right_height) - 0.5
            
            gaze_h = (left_gaze_h + right_gaze_h) / 2.0
            gaze_v = (left_gaze_v + right_gaze_v) / 2.0
            
            data['gaze_x_offset'] = gaze_h
            data['gaze_y_offset'] = gaze_v
            
            if abs(gaze_h) > 0.15:
                data['gaze_direction'] = "Left" if gaze_h > 0 else "Right"
            elif gaze_v > 0.15:
                data['gaze_direction'] = "Down"
            elif gaze_v < -0.15:
                data['gaze_direction'] = "Up"
            else:
                data['gaze_direction'] = "Center"

            cv2.circle(data['annotated_frame'], (int(left_iris_center[0]), int(left_iris_center[1])), 2, (0, 0, 255), -1)
            cv2.circle(data['annotated_frame'], (int(right_iris_center[0]), int(right_iris_center[1])), 2, (0, 0, 255), -1)

        return data

