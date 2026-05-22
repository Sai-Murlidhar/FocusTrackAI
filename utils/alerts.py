import os
import cv2
import time
import base64
import streamlit as st
from datetime import datetime
from utils.database import add_violation

SCREENSHOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "screenshots")
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

class AlertManager:
    def __init__(self):
        # Time-based tracking states for thresholds
        self.look_away_start = None
        self.face_missing_start = None
        
        # Cooldown structures (type -> timestamp of last log) to prevent database flood
        self.last_triggered = {}
        self.cooldown_seconds = 4.0  # Log at most once every 4 seconds per violation type

    def check_alerts(self, session_id, tracking_data, detection_data, frame):
        """
        Evaluates current frames and logs violations.
        Returns:
            list: List of active alert message strings.
            str: HTML/JS snippet to play sounds/voice, or None.
        """
        active_alerts = []
        sound_html = None
        voice_phrase = None
        timestamp = time.time()
        
        # 1. Check Face Missing
        if not tracking_data['face_detected']:
            if self.face_missing_start is None:
                self.face_missing_start = timestamp
            elif (timestamp - self.face_missing_start) >= 2.0:  # 2 seconds threshold
                msg = "Candidate Face Missing"
                active_alerts.append(msg)
                self._trigger_violation(session_id, "Face Missing", "High", frame, msg)
                voice_phrase = "Face not detected"
        else:
            self.face_missing_start = None

        # 2. Check Looking Away Too Long (Head Turn or Gaze Shift)
        looking_away = (
            tracking_data['gaze_direction'] != "Center" or 
            abs(tracking_data['yaw']) > 18.0 or 
            abs(tracking_data['pitch']) > 18.0
        )
        
        if tracking_data['face_detected'] and looking_away:
            if self.look_away_start is None:
                self.look_away_start = timestamp
            elif (timestamp - self.look_away_start) >= 3.0:  # 3 seconds threshold
                msg = "Looking Away From Screen"
                active_alerts.append(msg)
                self._trigger_violation(session_id, "Looking Away", "Medium", frame, msg)
                voice_phrase = "Please look at the screen"
        else:
            self.look_away_start = None

        # 3. Check Phone Detection (Immediate alert)
        if detection_data['phone_detected']:
            msg = "Cell Phone Detected"
            active_alerts.append(msg)
            self._trigger_violation(session_id, "Cell Phone", "Critical", frame, msg)
            voice_phrase = "Warning: Mobile phone detected"

        # 4. Check Multiple Faces
        if detection_data['people_count'] > 1:
            msg = f"Multiple Faces Detected ({detection_data['people_count']})"
            active_alerts.append(msg)
            self._trigger_violation(session_id, "Multiple People", "High", frame, msg)
            voice_phrase = "Warning: Multiple people detected"

        # 5. Check Suspicious Objects
        if detection_data['suspicious_objects']:
            items_str = ", ".join(detection_data['suspicious_objects'])
            msg = f"Suspicious Object: {items_str}"
            active_alerts.append(msg)
            self._trigger_violation(session_id, "Suspicious Object", "Medium", frame, msg)
            voice_phrase = f"Suspicious object: {items_str}"

        # Compile Web Audio / Text-To-Speech Synthesis alert
        if voice_phrase:
            sound_html = self.get_voice_synthesis_html(voice_phrase)
        elif len(active_alerts) > 0:
            sound_html = self.get_beep_synthesis_html()

        return active_alerts, sound_html

    def _trigger_violation(self, session_id, violation_type, severity, frame, alert_message):
        """Helper to capture screenshot and write to DB with cooldown checks."""
        # Check cooldown
        now = time.time()
        last_time = self.last_triggered.get(violation_type, 0.0)
        
        if (now - last_time) < self.cooldown_seconds:
            return  # Within cooldown, skip writing
            
        self.last_triggered[violation_type] = now
        
        # Save screenshot of violation
        filename = f"violation_{session_id}_{int(now)}_{violation_type.lower().replace(' ', '_')}.jpg"
        screenshot_path = os.path.join(SCREENSHOTS_DIR, filename)
        
        # Convert path to absolute clean string
        screenshot_path = os.path.abspath(screenshot_path)
        
        # Draw red warning overlay on the captured screenshot frame
        overlay_frame = frame.copy()
        cv2.putText(overlay_frame, f"VIOLATION: {alert_message.upper()}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        
        # Save frame to disk
        cv2.imwrite(screenshot_path, overlay_frame)
        
        # Log to SQLite database
        add_violation(session_id, violation_type, severity, screenshot_path)
        
        # Trigger Streamlit toast notification dynamically
        st.toast(f"🚨 {alert_message} logged!", icon="⚠️")

    @staticmethod
    def get_beep_synthesis_html():
        """Generates a client-side Web Audio API synthesizer for an alarm beep."""
        js_code = """
        <script>
        (function() {
            try {
                var AudioContext = window.AudioContext || window.webkitAudioContext;
                if (AudioContext) {
                    var context = new AudioContext();
                    var osc = context.createOscillator();
                    var gain = context.createGain();
                    
                    osc.connect(gain);
                    gain.connect(context.destination);
                    
                    osc.type = "sine";
                    osc.frequency.setValueAtTime(880, context.currentTime); // high tone
                    gain.gain.setValueAtTime(0.12, context.currentTime);
                    
                    osc.start();
                    osc.stop(context.currentTime + 0.18); // short beep
                }
            } catch (e) {
                console.error("WebAudio error:", e);
            }
        })();
        </script>
        """
        return js_code

    @staticmethod
    def get_voice_synthesis_html(phrase):
        """Generates client-side JavaScript Speech Synthesis to read warnings aloud."""
        js_code = f"""
        <script>
        (function() {{
            try {{
                if ('speechSynthesis' in window) {{
                    // Cancel any active speech
                    window.speechSynthesis.cancel();
                    var utterance = new SpeechSynthesisUtterance({repr(phrase)});
                    utterance.rate = 1.05;
                    utterance.pitch = 0.95;
                    utterance.volume = 0.85;
                    window.speechSynthesis.speak(utterance);
                }}
            }} catch (e) {{
                console.error("SpeechSynthesis error:", e);
            }}
        }})();
        </script>
        """
        return js_code
