import streamlit as st
import pandas as pd
import os
import plotly.express as px
import plotly.graph_objects as go

from utils.auth import is_logged_in, render_login_form, logout
from utils.database import get_all_sessions, get_session, get_session_violations

# 1. PAGE CONFIGURATION
# Stlying configuration will align with the parent app theme
st.set_page_config(
    page_title="Admin Panel - FocusTrack AI Portal",
    page_icon="🛡️",
    layout="wide"
)

# Reuse custom CSS styles for uniform visual design
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=Orbitron:wght@500;700;900&display=swap');
    
    .stApp {
        background-color: #030712;
        color: #f3f4f6;
        font-family: 'Inter', sans-serif;
    }
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Logo styling */
    .ft-logo {
        font-family: 'Orbitron', sans-serif;
        font-weight: 900;
        font-size: 2rem;
        background: linear-gradient(90deg, #00f2fe 0%, #ff007f 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: 2px;
    }
    
    .ft-sublogo {
        font-size: 0.75rem;
        color: #94a3b8;
        letter-spacing: 4px;
        text-transform: uppercase;
        margin-bottom: 2rem;
    }
    
    /* Metrics panel cards */
    .glass-card {
        background: rgba(17, 24, 39, 0.6);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
        margin-bottom: 1.2rem;
        transition: transform 0.3s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-3px);
        border-color: rgba(0, 242, 254, 0.25);
    }
    
    .card-neon-blue { border-left: 5px solid #00f2fe; }
    .card-neon-pink { border-left: 5px solid #ff007f; }
    .card-neon-yellow { border-left: 5px solid #ffe259; }
    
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
    
    /* Status indicators */
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    .badge-high { background-color: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
    .badge-susp { background-color: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
    .badge-low { background-color: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }

    /* Tables custom scrollbar */
    div[data-testid="stTable"] {
        background-color: rgba(15, 23, 42, 0.45);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 12px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# 2. LOGIN GUARD CHECKS
if not is_logged_in():
    col_l, col_c, col_r = st.columns([1, 1.5, 1])
    with col_c:
        st.markdown("<br><br>", unsafe_allow_html=True)
        render_login_form()
else:
    # --- RENDER AUTHENTICATED ADMIN PANEL ---
    
    # Sidebar control options
    with st.sidebar:
        st.markdown("""
            <div style="margin-top: 1rem; margin-bottom: 1.5rem;">
                <span class="ft-logo">SECURE</span>
                <span class="ft-logo" style="background: linear-gradient(90deg, #ff007f 0%, #ff5252 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">CONTROL</span>
                <div class="ft-sublogo">ADMIN PRIVILEGES ACTIVE</div>
            </div>
        """, unsafe_allow_html=True)
        
        st.write("---")
        if st.button("🔐 LOGOUT SYSTEM", use_container_width=True):
            logout()
            st.success("Logged out successfully.")
            st.rerun()

    # Admin Header
    st.markdown("""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 2rem; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 1rem;">
            <div>
                <h1 style="margin: 0; font-family: 'Orbitron', sans-serif; font-size: 1.8rem; color: white;">FOCUSTRACK CONTROL CENTER</h1>
                <p style="margin: 0; color: #94a3b8; font-size: 0.85rem;">Audit logged sessions, view CV proctoring reports, and view violation evidence logs.</p>
            </div>
            <div>
                <span class="status-badge badge-low" style="font-size:0.8rem; padding: 0.3rem 0.8rem;">● Admin Terminal Secure</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # 3. STATISTICAL SUMMARIES CALCULATIONS
    sessions = get_all_sessions()
    
    if not sessions:
        st.info("No exam monitoring sessions have been logged yet. Complete a candidate session to view metrics.")
    else:
        # Global metric variables
        total_sessions = len(sessions)
        unique_candidates = len(set(s['candidate_id'] for s in sessions))
        high_risk_sessions = sum(1 for s in sessions if s['risk_score'] > 45.0)
        avg_focus = sum(s['focus_score'] for s in sessions) / total_sessions if total_sessions > 0 else 100.0

        # Row of global metric cards
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        
        with col_m1:
            st.markdown(f"""
                <div class="glass-card card-neon-blue">
                    <div class="card-title">Candidates Evaluated</div>
                    <div class="card-value">{unique_candidates}</div>
                </div>
            """, unsafe_allow_html=True)
            
        with col_m2:
            st.markdown(f"""
                <div class="glass-card card-neon-blue">
                    <div class="card-title">Total Sessions Logged</div>
                    <div class="card-value">{total_sessions}</div>
                </div>
            """, unsafe_allow_html=True)
            
        with col_m3:
            st.markdown(f"""
                <div class="glass-card card-neon-pink">
                    <div class="card-title">High Risk Incidents</div>
                    <div class="card-value">{high_risk_sessions}</div>
                </div>
            """, unsafe_allow_html=True)
            
        with col_m4:
            st.markdown(f"""
                <div class="glass-card card-neon-yellow">
                    <div class="card-title">Avg System Focus</div>
                    <div class="card-value">{avg_focus:.1f}%</div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # 4. FILTERABLE HISTORICAL VIEW
        st.markdown("### SESSION HISTORY AUDIT TABLE")
        
        # Filters UI
        col_f1, col_f2, col_f3 = st.columns([1.5, 1, 1])
        search_query = col_f1.text_input("Search by Candidate Name or Roll Number", placeholder="e.g. John Doe")
        status_filter = col_f2.selectbox("Filter Status:", ["All Statuses", "Completed", "Running"])
        
        # Risk thresholds mapping filter
        risk_filter = col_f3.selectbox("Filter Risk Category:", ["All Risks", "High (>45%)", "Medium (15%-45%)", "Low (<15%)"])
        
        # Convert sqlite session results to pandas dataframe
        df = pd.DataFrame(sessions)
        
        # Map risk tags
        def get_risk_tag(score):
            if score <= 15: return "Low Risk"
            elif score <= 45: return "Medium/Suspicious"
            else: return "High Risk"
        df["Risk Level"] = df["risk_score"].apply(get_risk_tag)

        # Apply search and dropdown filters
        if search_query:
            df = df[df["candidate_name"].str.contains(search_query, case=False) | 
                    df["candidate_roll"].str.contains(search_query, case=False)]
            
        if status_filter != "All Statuses":
            df = df[df["status"] == status_filter]
            
        if risk_filter != "All Risks":
            if risk_filter.startswith("High"):
                df = df[df["risk_score"] > 45.0]
            elif risk_filter.startswith("Medium"):
                df = df[(df["risk_score"] > 15.0) & (df["risk_score"] <= 45.0)]
            else:
                df = df[df["risk_score"] <= 15.0]

        # Display historical data grid
        if df.empty:
            st.warning("No records matched the selected query filters.")
        else:
            # Re-order and polish column headers for render
            display_df = df[[
                "id", "candidate_name", "candidate_roll", 
                "start_time", "end_time", "focus_score", 
                "risk_score", "Risk Level", "status"
            ]].copy()
            
            display_df.columns = [
                "Session ID", "Candidate Name", "Enrollment ID", 
                "Start Time", "End Time", "Focus Score %", 
                "Risk Score %", "Risk Level", "Session Status"
            ]
            
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.write("---")
        st.markdown("<br>", unsafe_allow_html=True)

        # 5. DETAILED INSPECTION DRILLDOWN PANEL
        st.markdown("### SESSION DRILLDOWN & EVIDENCE REPLAY")
        
        # Dropdown to select session to inspect
        session_list = [f"Session {s['id']} - {s['candidate_name']} ({s['candidate_roll']})" for s in sessions]
        selected_session_str = st.selectbox("Select Proctoring Session to Inspect:", session_list)
        
        if selected_session_str:
            # Extract session ID from dropdown string
            selected_session_id = int(selected_session_str.split(" ")[1])
            session_data = get_session(selected_session_id)
            violations_data = get_session_violations(selected_session_id)
            
            # Drilldown UI Layout
            col_d1, col_d2 = st.columns([1, 1.2])
            
            with col_d1:
                # Meta card details
                # Map risk color badge
                r_tag = get_risk_tag(session_data['risk_score'])
                if r_tag == "Low Risk":
                    r_badge = f"<span class='status-badge badge-low'>{r_tag}</span>"
                elif r_tag == "Medium/Suspicious":
                    r_badge = f"<span class='status-badge badge-susp'>{r_tag}</span>"
                else:
                    r_badge = f"<span class='status-badge badge-high'>{r_tag}</span>"
                    
                st.markdown(f"""
                    <div class="glass-card card-neon-blue">
                        <div class="card-title">CANDIDATE LOG DETAILS</div>
                        <table style="width:100%; font-size:0.85rem; color:#cbd5e1; border-collapse:collapse;">
                            <tr><td style="padding:4px 0; font-weight:bold;">Name:</td><td>{session_data['candidate_name']}</td></tr>
                            <tr><td style="padding:4px 0; font-weight:bold;">Enrollment ID:</td><td>{session_data['candidate_roll']}</td></tr>
                            <tr><td style="padding:4px 0; font-weight:bold;">Email:</td><td>{session_data['candidate_email']}</td></tr>
                            <tr><td style="padding:4px 0; font-weight:bold;">Session Started:</td><td>{session_data['start_time']}</td></tr>
                            <tr><td style="padding:4px 0; font-weight:bold;">Session Ended:</td><td>{session_data['end_time'] or "Active/Incomplete"}</td></tr>
                            <tr><td style="padding:4px 0; font-weight:bold;">Status:</td><td>{session_data['status']}</td></tr>
                            <tr><td style="padding:4px 0; font-weight:bold;">Average Focus:</td><td><b>{session_data['focus_score']}%</b></td></tr>
                            <tr><td style="padding:4px 0; font-weight:bold;">Integrity Level:</td><td>{r_badge} <b>({session_data['risk_score']}%)</b></td></tr>
                        </table>
                    </div>
                """, unsafe_allow_html=True)
                
                # Download link if PDF report exists
                pdf_file_path = session_data.get('report_path')
                if pdf_file_path and os.path.exists(pdf_file_path):
                    with open(pdf_file_path, "rb") as report_file:
                        pdf_bytes = report_file.read()
                    st.download_button(
                        label="📥 DOWNLOAD SECURE PDF REPORT",
                        data=pdf_bytes,
                        file_name=os.path.basename(pdf_file_path),
                        mime="application/pdf",
                        use_container_width=True
                    )
                else:
                    st.info("PDF Report not generated or session was aborted.")
                    
            with col_d2:
                # Plotly metrics charts for this session
                # If behavior_distribution wasn't tracked fully, we render a representation based on violations
                st.markdown("##### BEHAVIOR BREAKDOWN")
                
                # Mock a distribution representing this candidate's metrics for visual rendering
                focused_share = max(10, int(session_data['focus_score']))
                remaining = 100 - focused_share
                
                if len(violations_data) > 0:
                    distracted_share = int(remaining * 0.5)
                    suspicious_share = int(remaining * 0.3)
                    malpractice_share = remaining - distracted_share - suspicious_share
                else:
                    distracted_share = remaining
                    suspicious_share = 0
                    malpractice_share = 0
                    
                pie_df = pd.DataFrame({
                    "Behavior State": ["Focused", "Distracted", "Suspicious", "Malpractice"],
                    "Time Share": [focused_share, distracted_share, suspicious_share, malpractice_share]
                })
                
                # Filter classes with 0 values to clean chart
                pie_df = pie_df[pie_df["Time Share"] > 0]
                
                fig = px.pie(
                    pie_df, values="Time Share", names="Behavior State",
                    color="Behavior State",
                    color_discrete_map={
                        "Focused": "#00f2fe",
                        "Distracted": "#ffe259",
                        "Suspicious": "#ff9900",
                        "Malpractice": "#ff007f"
                    },
                    hole=0.4
                )
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#94a3b8',
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=180,
                    showlegend=True
                )
                st.plotly_chart(fig, use_container_width=True)

            st.write("---")
            
            # Violations Log Sub-table
            st.markdown("#### PROCTORING ALERT LOG")
            if not violations_data:
                st.success("No violations were logged during this session.")
            else:
                # Map lists
                viol_df = pd.DataFrame(violations_data)
                
                # Format severity badges
                def format_severity(sev):
                    if sev == "Critical":
                        return "🔴 CRITICAL"
                    elif sev == "High":
                        return "🟠 HIGH"
                    else:
                        return "🟡 MEDIUM"
                viol_df["Severity Badge"] = viol_df["severity"].apply(format_severity)
                
                display_viol = viol_df[["timestamp", "type", "Severity Badge", "screenshot_path"]].copy()
                display_viol.columns = ["Timestamp", "Violation Type", "Severity Threat", "Evidence File"]
                
                st.dataframe(display_viol, use_container_width=True, hide_index=True)
                
                # Visual screenshot logs gallery (Session Replay Thumbnails)
                st.markdown("#### DIGITAL VIOLATION EVIDENCE CAPTURES")
                
                # Select only violations that have actual screenshots on disk
                evidence_list = [v for v in violations_data if v['screenshot_path'] and os.path.exists(v['screenshot_path'])]
                
                if not evidence_list:
                    st.info("No screenshot captures available for this session.")
                else:
                    # Render screenshots in a columns layout grid
                    img_cols = st.columns(4)
                    for idx, ev in enumerate(evidence_list):
                        col_idx = idx % 4
                        with img_cols[col_idx]:
                            # Relative path loading
                            st.image(
                                ev['screenshot_path'], 
                                caption=f"[{ev['timestamp']}] {ev['type']} ({ev['severity'].upper()})",
                                use_container_width=True
                            )
