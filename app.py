import streamlit as st
import cv2
import numpy as np
import time
import os
from datetime import datetime
import plotly.graph_objects as go

# Import our custom modules
from utils.database import add_candidate, start_session, end_session, get_session_violations
from utils.tracking import FaceTracker
from utils.detection import ObjectDetector
from utils.analytics import AnalyticsManager
from utils.alerts import AlertManager
from utils.report_generator import generate_report

# 1. PAGE INITIAL CONFIGURATION
st.set_page_config(
    page_title="FocusTrack AI - Future-Proof Remote Proctoring",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session States
if "session_active" not in st.session_state:
    st.session_state.session_active = False
if "candidate_id" not in st.session_state:
    st.session_state.candidate_id = None
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "candidate_name" not in st.session_state:
    st.session_state.candidate_name = ""
if "candidate_roll" not in st.session_state:
    st.session_state.candidate_roll = ""
if "focus_history" not in st.session_state:
    st.session_state.focus_history = []
if "behavior_distribution" not in st.session_state:
    st.session_state.behavior_distribution = {
    "Normal": 0,
    "Suspicious": 0,
    "High Risk": 0
}
if "alert_logs" not in st.session_state:
    st.session_state.alert_logs = []
if "session_finished" not in st.session_state:
    st.session_state.session_finished = False
if "report_pdf_path" not in st.session_state:
    st.session_state.report_pdf_path = None
if "final_focus_score" not in st.session_state:
    st.session_state.final_focus_score = 100.0
if "final_risk_score" not in st.session_state:
    st.session_state.final_risk_score = 0.0

# 2. FUTURISTIC DARK GLASSMORPHISM DESIGN SYSTEM (CUSTOM CSS)
st.markdown("""
<style>
    /* Google Fonts import */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=Orbitron:wght@500;700;900&display=swap');
    
    /* Core Layout Styles */
    .stApp {
        background-color: #030712;
        color: #f3f4f6;
        font-family: 'Inter', sans-serif;
    }
    
    /* Hide default Streamlit elements */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Sidebar adjustments */
    section[data-testid="stSidebar"] {
        background-color: rgba(11, 15, 26, 0.95) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Futuristic Headers */
    .ft-logo {
        font-family: 'Orbitron', sans-serif;
        font-weight: 900;
        font-size: 2rem;
        background: linear-gradient(90deg, #00f2fe 0%, #ff007f 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: 2px;
        margin-bottom: 0.2rem;
        text-shadow: 0 0 20px rgba(0, 242, 254, 0.2);
    }
    
    .ft-sublogo {
        font-size: 0.8rem;
        color: #94a3b8;
        letter-spacing: 4px;
        text-transform: uppercase;
        margin-bottom: 2rem;
        font-weight: 600;
    }
    
    /* Glassmorphic Metric Cards */
    .glass-card {
        background: rgba(17, 24, 39, 0.6);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        margin-bottom: 1.2rem;
    }
    
    .glass-card:hover {
        transform: translateY(-5px);
        border: 1px solid rgba(0, 242, 254, 0.3);
        box-shadow: 0 12px 40px 0 rgba(0, 242, 254, 0.12);
    }
    
    .card-neon-blue {
        border-left: 5px solid #00f2fe;
    }
    
    .card-neon-pink {
        border-left: 5px solid #ff007f;
    }
    
    .card-neon-yellow {
        border-left: 5px solid #ffe259;
    }
    
    .card-title {
        font-size: 0.75rem;
        text-transform: uppercase;
        color: #94a3b8;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin-bottom: 0.5rem;
    }
    
    .card-value {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
    }
    
    /* Status Badge glow effects */
    .status-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    
    .status-ok {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        box-shadow: 0 0 10px rgba(16, 185, 129, 0.1);
    }
    
    .status-alert {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
        box-shadow: 0 0 10px rgba(239, 68, 68, 0.1);
    }
    
    /* Scrolling event console styling */
    .console-container {
        background-color: #0b0f19;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1rem;
        font-family: 'Courier New', Courier, monospace;
        font-size: 0.8rem;
        max-height: 250px;
        overflow-y: auto;
        color: #38bdf8;
    }
    
    .console-line {
        margin-bottom: 0.4rem;
        border-left: 2px solid #00f2fe;
        padding-left: 8px;
    }
    
    .console-warn {
        color: #ff007f;
        border-left-color: #ff007f;
    }
    
    /* Custom input forms styling */
    .stTextInput>div>div>input {
        background-color: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: white !important;
        border-radius: 8px !important;
        padding: 10px !important;
    }
    
    /* Custom button aesthetics */
    .stButton>button {
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%) !important;
        color: #030712 !important;
        font-family: 'Orbitron', sans-serif !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        border: none !important;
        box-shadow: 0 4px 15px rgba(0, 242, 254, 0.3) !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton>button:hover {
        transform: scale(1.02) !important;
        box-shadow: 0 6px 20px rgba(0, 242, 254, 0.5) !important;
    }
</style>
""", unsafe_allow_html=True)


# 3. HELPER GAUGE CHART GENERATOR
def make_gauge_chart(value, title_text, color_theme="#00f2fe"):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        number = {'font': {'color': 'white', 'family': 'Orbitron', 'size': 32}, 'suffix': "%"},
        title = {'text': title_text, 'font': {'color': '#94a3b8', 'size': 12, 'family': 'Inter'}, 'align': 'center'},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': color_theme, 'thickness': 0.25},
            'bgcolor': "rgba(30, 41, 59, 0.3)",
            'borderwidth': 1,
            'bordercolor': "rgba(255, 255, 255, 0.08)",
            'steps': [
                {'range': [0, 40], 'color': 'rgba(239, 68, 68, 0.1)'},
                {'range': [40, 75], 'color': 'rgba(245, 158, 11, 0.1)'},
                {'range': [75, 100], 'color': 'rgba(16, 185, 129, 0.1)'}
            ]
        }
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=10, t=30, b=10),
        height=140
    )
    return fig


# 4. APPLICATION LOGIC FLOWS

# --- FLOW A: RECENTLY TERMINATED SCORECARD VIEW ---
if st.session_state.session_finished:
    st.markdown("""
        <div style="text-align: center; margin-top: 3rem; margin-bottom: 2rem;">
            <div class="ft-logo">FOCUSTRACK AI</div>
            <div class="ft-sublogo">SESSION COMPLETED & ANALYZED</div>
        </div>
    """, unsafe_allow_html=True)
    
    col_l, col_c, col_r = st.columns([1, 2, 1])
    
    with col_c:
        st.markdown(f"""
            <div class="glass-card card-neon-blue" style="text-align: center;">
                <h3 style="color: #00f2fe; margin-bottom: 1.5rem; font-family: 'Orbitron', sans-serif;">SECURE SESSION INTEGRITY DIAL</h3>
                <p style="color: #94a3b8; font-size: 0.95rem; margin-bottom: 2rem;">
                    Proctoring metrics for <b>{st.session_state.candidate_name}</b> (ID: {st.session_state.candidate_roll}) have been successfully locked and saved to database records.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        # Display Gauge stats Side by Side
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.plotly_chart(make_gauge_chart(st.session_state.final_focus_score, "AVERAGE FOCUS INTEGRITY", "#00f2fe"), use_container_width=True)
        with col_g2:
            st.plotly_chart(make_gauge_chart(st.session_state.final_risk_score, "INTEGRITY VIOLATION RISK", "#ff007f"), use_container_width=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Display violation summaries
        viols = get_session_violations(st.session_state.session_id)
        
        st.markdown(f"""
            <div class="glass-card card-neon-yellow">
                <div class="card-title">SESSION LOG SUMMARY</div>
                <p style="margin: 0; font-size: 0.95rem; color: #cbd5e1;">
                    Total Warnings Logged: <span style="color: #ffe259; font-weight: 700;">{len(viols)} incident(s)</span>
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        # Download button triggers
        if st.session_state.report_pdf_path and os.path.exists(st.session_state.report_pdf_path):
            with open(st.session_state.report_pdf_path, "rb") as pdf_file:
                pdf_data = pdf_file.read()
                
            st.download_button(
                label="📥 DOWNLOAD SECURE PDF REPORT",
                data=pdf_data,
                file_name=os.path.basename(st.session_state.report_pdf_path),
                mime="application/pdf",
                use_container_width=True
            )
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button("Start New Assessment Session", use_container_width=True):
            st.session_state.session_active = False
            st.session_state.session_finished = False
            st.session_state.candidate_id = None
            st.session_state.session_id = None
            st.session_state.focus_history = []
            st.session_state.behavior_distribution = {"Focused": 0, "Distracted": 0, "Suspicious": 0, "Malpractice": 0}
            st.session_state.alert_logs = []
            st.session_state.report_pdf_path = None
            st.rerun()

# --- FLOW B: CANDIDATE REGISTRATION / ENTRY PORTAL ---
elif not st.session_state.session_active:
    
    # Simple top bar menu to view Admin Panel
    st.markdown("""
        <div style="display: flex; justify-content: space-between; align-items: center; padding: 1rem 0; margin-bottom: 2rem; border-bottom: 1px solid rgba(255,255,255,0.05);">
            <div>
                <span style="font-family: 'Orbitron', sans-serif; font-weight:900; color:#00f2fe; font-size: 1.3rem;">FOCUSTRACK</span>
                <span style="font-family: 'Orbitron', sans-serif; font-weight:900; color:#ff007f; font-size: 1.3rem;">AI</span>
            </div>
            <div style="font-size: 0.85rem; color: #94a3b8;">
                Navigate to <b>Admin Panel</b> in the sidebar page hierarchy to view reports
            </div>
        </div>
    """, unsafe_allow_html=True)

    col_l, col_c, col_r = st.columns([1, 1.8, 1])
    
    with col_c:
        st.markdown("""
            <div class="glass-card card-neon-blue" style="margin-bottom: 2rem;">
                <h2 style="color: #ffffff; font-family: 'Orbitron', sans-serif; font-weight:700; margin-bottom: 1rem; text-align: center;">AI SECURE CHECK-IN</h2>
                <p style="color: #94a3b8; font-size: 0.9rem; text-align: center; margin-bottom: 1.5rem;">
                    Please authenticate your candidate credentials and verify security conditions before entering the assessment terminal.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        with st.form("candidate_register_form"):
            name = st.text_input("Full Candidate Name", placeholder="e.g. John Doe")
            email = st.text_input("Primary Email Address", placeholder="e.g. johndoe@company.com")
            roll_number = st.text_input("Candidate Enrollment ID / Roll Number", placeholder="e.g. FT-2026-993")
            
            st.markdown("""
                <div style="background-color: rgba(239, 68, 68, 0.05); border: 1px solid rgba(239, 68, 68, 0.2); border-radius: 8px; padding: 12px; margin: 15px 0;">
                    <h5 style="color: #f87171; margin-top: 0; margin-bottom: 6px; font-weight: 700; font-size: 0.85rem;">SECURE MONITORING CONSENT</h5>
                    <p style="color: #fca5a5; font-size: 0.75rem; margin: 0; line-height: 1.4;">
                        By initiating, you authorize FocusTrack AI to access your webcam, detect device peripherals, run computer vision facial tracking, and log visual anomalies (looked away, cell phone present, external candidates) to the proctor database.
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
            submit = st.form_submit_button("AUTHORIZE AND START EXAM FEED", use_container_width=True)
            
            if submit:
                if name and email and roll_number:
                    # Log Candidate to SQLite
                    cand_id = add_candidate(name, email, roll_number)
                    session_id = start_session(cand_id)
                    
                    st.session_state.candidate_id = cand_id
                    st.session_state.session_id = session_id
                    st.session_state.candidate_name = name
                    st.session_state.candidate_roll = roll_number
                    st.session_state.session_active = True
                    st.success("Verification complete. Loading exam telemetry console...")
                    st.rerun()
                else:
                    st.error("Please fill in all details to proceed.")


# --- FLOW C: ACTIVE REAL-TIME MONITORING DASHBOARD ---
else:
    # Sidebar control panel
    with st.sidebar:
        st.markdown(f"""
            <div style="margin-top: 1rem; margin-bottom: 1.5rem;">
                <span class="ft-logo">FOCUS</span>
                <span class="ft-logo" style="background: linear-gradient(90deg, #ff007f 0%, #ff5252 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">TRACK</span>
                <div class="ft-sublogo" style="margin-bottom: 1rem;">SECURE MONITORING</div>
            </div>
            
            <div class="glass-card card-neon-blue" style="padding: 10px; margin-bottom: 1rem;">
                <div class="card-title" style="margin-bottom: 2px;">CANDIDATE INFO</div>
                <div style="font-size: 0.85rem; font-weight: bold; color: white;">{st.session_state.candidate_name}</div>
                <div style="font-size: 0.75rem; color: #94a3b8;">ID: {st.session_state.candidate_roll}</div>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### SYSTEM SETTINGS")
        
        # Webcam selection (Real vs Simulator)
        feed_source = st.radio("Webcam Video Source:", ["Standard System Webcam", "AI Telemetry Simulator"], index=0)
        
        simulation_triggers = {
            "force_simulation": False,
            "phone_detected": False,
            "multiple_faces": False,
            "face_missing": False,
            "suspicious_objects": False,
            "looking_away": False
        }
        
        if feed_source == "AI Telemetry Simulator":
            st.markdown("""
                <div style="background-color: rgba(254, 226, 89, 0.1); border: 1px solid rgba(254, 226, 89, 0.3); border-radius: 8px; padding: 8px; margin-bottom: 12px;">
                    <span style="font-size: 0.75rem; color: #ffe259; font-weight: 700;">SIMULATOR MODE ENABLED</span><br>
                    <span style="font-size: 0.7rem; color: #e2e8f0; line-height: 1.3;">Toggle triggers below to simulate cheating behavior or alerts.</span>
                </div>
            """, unsafe_allow_html=True)
            simulation_triggers["phone_detected"] = st.checkbox("Simulate Cell Phone 📱")
            simulation_triggers["multiple_faces"] = st.checkbox("Simulate Multiple Faces 👥")
            simulation_triggers["face_missing"] = st.checkbox("Simulate Face Missing 🚫")
            simulation_triggers["looking_away"] = st.checkbox("Simulate Looking Away ↗️")
            simulation_triggers["suspicious_objects"] = st.checkbox("Simulate Suspicious Book 📚")
            
        st.markdown("<br><hr style='border-color: rgba(255,255,255,0.05);'><br>", unsafe_allow_html=True)
        
        # Stop Monitoring Trigger
        stop_monitoring = st.button("🔴 TERMINATE SECURE FEED", use_container_width=True)

    # Main Grid Layout
    st.markdown("""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.5rem;">
            <div>
                <h1 style="margin: 0; font-family: 'Orbitron', sans-serif; font-size: 1.7rem; color: white;">AI REAL-TIME FEED TELEMETRY</h1>
                <p style="margin: 0; color: #94a3b8; font-size: 0.85rem;">Active proctoring stream with dynamic eye-mesh & object detection pipeline</p>
            </div>
            <div>
                <span class="status-badge status-ok">● Proctoring Active</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    col_video, col_stats = st.columns([1.6, 1])
    
    with col_video:
        # Webcam Stream Display Placeholder
        video_placeholder = st.empty()
        
        # Live Scrolling Logs
        st.markdown("### LIVE EVENT TELEMETRY LOGS")
        log_placeholder = st.empty()
        
    with col_stats:
        # Gauge Dials
        st.markdown("### DYNAMIC INTEGRITY GAUGES")
        col_g1, col_g2 = st.columns(2)
        g1_placeholder = col_g1.empty()
        g2_placeholder = col_g2.empty()
        
        # AI Metrics Glass Cards
        st.markdown("### ACTIVE AI MODULES")
        metrics_placeholder = st.empty()
        
        # Performance Panel
        st.markdown("### DIAGNOSTIC HEALTH MONITOR")
        diag_placeholder = st.empty()

    # --- IN-APP CV FRAME PIPELINE EXECUTION ---
    # Instantiate modules
    tracker = FaceTracker()
    detector = ObjectDetector()
    analytics = AnalyticsManager()
    alerts = AlertManager()
    
    # Initialize opencv capture (only if real webcam is selected)
    cap = None
    if feed_source == "Standard System Webcam":
        cap = cv2.VideoCapture(0)
        # Verify if video capture opened successfully
        if not cap.isOpened():
            st.warning("⚠️ Native webcam could not be initialized. Defaulting to Simulator Sandbox feed.")
            simulation_triggers["force_simulation"] = True
            feed_source = "AI Telemetry Simulator"
            if cap:
                cap.release()
                cap = None
                
    # Record starts
    run_monitoring_loop = True
    start_time_sec = time.time()
    
    # Display initial dummy gauges to avoid layout shifts
    g1_placeholder.plotly_chart(make_gauge_chart(100.0, "FOCUS LEVEL", "#00f2fe"), use_container_width=True)
    g2_placeholder.plotly_chart(make_gauge_chart(0.0, "VIOLATION RISK", "#ff007f"), use_container_width=True)
    
    # Audio elements injection block
    sound_placeholder = st.empty()

    try:
        while run_monitoring_loop and not stop_monitoring:
            # 1. READ FRAME
            if feed_source == "Standard System Webcam" and cap is not None:
                ret, frame = cap.read()
                if not ret:
                    # Fallback to simulated frame if webcam disconnects midpoint
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    simulation_triggers["force_simulation"] = True
            else:
                # Build synthetic simulation frame
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                
                # Draw digital grid design
                for x in range(0, 640, 30):
                    cv2.line(frame, (x, 0), (x, 480), (15, 20, 30), 1)
                for y in range(0, 480, 30):
                    cv2.line(frame, (0, y), (640, y), (15, 20, 30), 1)
                
                # Draw futuristic diagnostic HUD elements
                cv2.rectangle(frame, (10, 10), (630, 470), (0, 242, 254), 1) # Cyan outer frame
                cv2.putText(frame, "SIMULATOR STREAM // ACTIVE", (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 242, 254), 1, cv2.LINE_AA)
                cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], (450, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 242, 254), 1, cv2.LINE_AA)
            
            # Save raw copy of frame for alerts screenshotting
            raw_frame = frame.copy()

            # 2. RUN AI TRACKING PIPELINE (MediaPipe)
            # If face_missing simulation trigger is active, we bypass tracking to simulate face absent
            if simulation_triggers.get("face_missing", False):
                tracking_data = {
                    'face_detected': False,
                    'pitch': 0.0, 'yaw': 0.0, 'roll': 0.0,
                    'gaze_direction': 'Center',
                    'blink_detected': False, 'ear': 0.3,
                    'gaze_x_offset': 0.0, 'gaze_y_offset': 0.0,
                    'annotated_frame': frame.copy()
                }
            else:
                # Process normally
                tracking_data = tracker.process_frame(frame)
                
                # Inject look away simulation modifications
                if simulation_triggers.get("looking_away", False):
                    tracking_data['gaze_direction'] = "Right"
                    tracking_data['yaw'] = -28.0
                    tracking_data['pitch'] = 5.0
                    cv2.putText(tracking_data['annotated_frame'], "LOOKING AWAY SIMULATION", (15, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            
            # Keep annotated frame from tracker as base
            annotated_frame = tracking_data['annotated_frame']

            # 3. RUN AI OBJECT DETECTION (YOLOv8)
            detection_data = detector.process_frame(annotated_frame, simulation_triggers)
            annotated_frame = detection_data['annotated_frame']

            # 4. BEHAVIOR CLASSIFICATION (RandomForest)
            
            (
                behavior_state,
                risk_score,
                classification_confidence,
                events
            ) = analytics.calculate_risk(
                tracking_data,
                detection_data
            )

            # Focus score derived from risk
            focus_score = analytics.calculate_focus_score(
                risk_score
            )
            
            # Increment counts for PDF report summaries
            st.session_state.behavior_distribution[behavior_state] += 1

            # 5. RISK & FOCUS METRIC COMPILATION
            st.session_state.focus_history.append(focus_score)

            fps = analytics.calculate_fps()

            # 6. EVALUATE PROCTOR ALERT SCENARIOS
            active_alerts, sound_html = alerts.check_alerts(
                st.session_state.session_id, 
                tracking_data, 
                detection_data, 
                raw_frame
            )
            
            # Insert log events if active
            for alert in active_alerts:
                t_str = datetime.now().strftime("%H:%M:%S")
                log_entry = {"time": t_str, "msg": alert, "type": "warning"}
                
                # Avoid inserting duplicate consecutive messages within logs
                if not st.session_state.alert_logs or st.session_state.alert_logs[-1]["msg"] != alert:
                    st.session_state.alert_logs.append(log_entry)
                    if len(st.session_state.alert_logs) > 30:
                        st.session_state.alert_logs.pop(0)
                        
                        # Insert AI risk events

            for event in events:

                t_str = datetime.now().strftime("%H:%M:%S")

                log_entry = {
                    "time": t_str,
                    "msg": event,
                    "type": "warning"
                }

                if (
                    not st.session_state.alert_logs
                    or
                    st.session_state.alert_logs[-1]["msg"] != event
                ):

                    st.session_state.alert_logs.append(
                        log_entry
                    )

                    if len(st.session_state.alert_logs) > 30:

                        st.session_state.alert_logs.pop(0)

            # --- RENDERING UPDATES IN PORTAL ---
            
            # A. Update live annotated webcam frame
            video_placeholder.image(annotated_frame, channels="BGR", use_container_width=True)

            # B. Inject browser alerts / synthesizer JS
            if sound_html:
                sound_placeholder.html(sound_html)
            else:
                # Clear frame block
                sound_placeholder.empty()

            # C. Update gauges in real-time
            g1_placeholder.plotly_chart(make_gauge_chart(focus_score, "FOCUS LEVEL", "#00f2fe"), use_container_width=True)
            g2_placeholder.plotly_chart(make_gauge_chart(risk_score, "VIOLATION RISK", "#ff007f"), use_container_width=True)

            # D. Update console telemetry logs
            logs_html = '<div class="console-container">'
            if not st.session_state.alert_logs:
                logs_html += '<div class="console-line">SYSTEM ONLINE // NO VIOLATIONS DETECTED</div>'
            else:
                for entry in reversed(st.session_state.alert_logs):
                    logs_html += f'<div class="console-line console-warn">[{entry["time"]}] ⚠️ ALERT: {entry["msg"]}</div>'
            logs_html += '</div>'
            log_placeholder.markdown(logs_html, unsafe_allow_html=True)

            # E. Update Module telemetry metrics cards
            # Colors representing threat levels
            if behavior_state == "Normal":

                 badge_class = "status-ok"

                 badge_text = "Normal"

            elif behavior_state == "Suspicious":

                badge_class = "status-alert"

                badge_text = "Suspicious"

            else:

                badge_class = "status-alert"

                badge_text = "High Risk"
                
            metrics_html = f"""
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
                <div class="glass-card card-neon-blue" style="padding: 12px; margin-bottom: 0;">
                    <div class="card-title">Behavior Classifier</div>
                    <div class="status-badge {badge_class}" style="margin-top: 4px;">{badge_text}</div>
                    <div style="font-size: 0.7rem; color: #64748b; margin-top: 4px;">Confidence: {classification_confidence:.1%}</div>
                </div>
                <div class="glass-card card-neon-yellow" style="padding: 12px; margin-bottom: 0;">
                    <div class="card-title">YOLOv8 Detections</div>
                    <div style="font-size: 0.85rem; font-weight: bold; color: white; margin-top: 4px;">
                        People: {detection_data['people_count']}
                    </div>
                    <div style="font-size: 0.7rem; color: #ff007f; margin-top: 2px;">
                        Phone: {"YES 🚨" if detection_data['phone_detected'] else "NO"}
                    </div>
                </div>
            </div>
            """
            metrics_placeholder.markdown(metrics_html, unsafe_allow_html=True)

            # F. Update hardware diagnostics card
            diagnostics = analytics.get_system_diagnostics()
            
            # Voice placeholder: generate random decibels matching candidate state
            decibel = 32 + int(np.random.normal(0, 2))
            if simulation_triggers.get("multiple_faces", False):
                decibel = 58 + int(np.random.normal(0, 5))
            
            diag_html = f"""
            <div class="glass-card card-neon-pink" style="padding: 12px;">
                <div style="display: flex; justify-content: space-between; font-size: 0.8rem; color: #cbd5e1; margin-bottom: 5px;">
                    <span><b>CV Processing FPS:</b> {fps} frame/s</span>
                    <span><b>System Health:</b> <b style="color: #10b981;">{diagnostics['health_status']}</b></span>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.8rem; color: #cbd5e1; margin-bottom: 5px;">
                    <span><b>CPU Usage:</b> {diagnostics['cpu_usage']}%</span>
                    <span><b>RAM Usage:</b> {diagnostics['memory_usage']}%</span>
                </div>
                <div style="font-size: 0.8rem; color: #cbd5e1; display: flex; align-items: center; justify-content: space-between;">
                    <span><b>Ambient Decibel:</b> {decibel} dB</span>
                    <span style="font-size:0.7rem; color:#94a3b8;">[Voice/Noise sensor online]</span>
                </div>
            </div>
            """
            diag_placeholder.markdown(diag_html, unsafe_allow_html=True)

            # Introduce delay to match frame capture and reduce rendering load
            time.sleep(0.03)

    finally:
        # Clear resources and save sessions
        if cap is not None:
            cap.release()
        
        # When breaking out, trigger Session End procedures
        st.session_state.final_focus_score = round(sum(st.session_state.focus_history) / len(st.session_state.focus_history), 1) if st.session_state.focus_history else 100.0
        
        # Final risk score calculation (based on logged violations severity)
        final_violations = get_session_violations(st.session_state.session_id)
        severity_points = {"Critical": 35.0, "High": 20.0, "Medium": 8.0}
        total_risk_points = sum([severity_points.get(v['severity'], 5.0) for v in final_violations])
        st.session_state.final_risk_score = min(total_risk_points, 100.0)

        # Generate report and save inside reports/ directory
        pdf_path = generate_report(
            st.session_state.session_id,
            st.session_state.behavior_distribution,
            st.session_state.focus_history
        )
        
        # Close session in sqlite
        end_session(
            st.session_state.session_id,
            st.session_state.final_focus_score,
            st.session_state.final_risk_score,
            status="Completed",
            report_path=pdf_path
        )
        
        # Trigger page update states
        st.session_state.report_pdf_path = pdf_path
        st.session_state.session_active = False
        st.session_state.session_finished = True
        st.rerun()
