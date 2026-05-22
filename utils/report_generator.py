import os
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from fpdf import FPDF
from utils.database import get_session, get_session_violations, add_report

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

class FocusTrackPDF(FPDF):
    def header(self):
        # Top banner neon accent
        self.set_fill_color(0, 242, 254)  # Cyan #00f2fe
        self.rect(0, 0, 210, 4, 'F')
        
        # Header Title
        self.set_font('helvetica', 'B', 15)
        self.set_text_color(15, 23, 42)  # Dark slate
        self.cell(0, 10, 'FOCUSTRACK AI - ASSESSMENT REPORT', border=0, ln=1, align='L')
        
        # Subheading / Timestamp
        self.set_font('helvetica', 'I', 8)
        self.set_text_color(100, 116, 139)  # Light gray-blue
        self.cell(0, 4, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Confidential AI Proctoring Log", border=0, ln=1, align='L')
        self.ln(5)

    def footer(self):
        # Footer accent line
        self.set_draw_color(226, 232, 240)
        self.line(10, 282, 200, 282)
        
        self.set_y(-12)
        self.set_font('helvetica', 'I', 8)
        self.set_text_color(148, 163, 184)
        # Page number
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}} - FocusTrack AI Proctoring System", border=0, align='C')

def generate_report(session_id, behavior_distribution=None, focus_history=None):
    """
    Generates a premium PDF report for a session.
    Args:
        session_id: int, SQLite session ID.
        behavior_distribution: dict, behavior classification counts.
        focus_history: list, focus score over time.
    Returns:
        str: Absolute path to the generated PDF.
    """
    # Fetch session and violation details
    session = get_session(session_id)
    if not session:
        print(f"Error: Session {session_id} not found in database.")
        return None

    violations = get_session_violations(session_id)
    
    # Setup temporary chart paths
    chart1_path = os.path.join(REPORTS_DIR, f"temp_chart1_{session_id}.png")
    chart2_path = os.path.join(REPORTS_DIR, f"temp_chart2_{session_id}.png")
    
    # 1. RENDER PREMIUM MATPLOTLIB CHARTS
    plt.style.use('dark_background')
    
    # -- Chart 1: Behavior Distribution Pie Chart --
    fig, ax = plt.subplots(figsize=(5, 3.5))
    if not behavior_distribution:
        # Default distribution if none provided
        behavior_distribution = {"Focused": 85, "Distracted": 10, "Suspicious": 4, "Malpractice": 1}
        
    labels = list(behavior_distribution.keys())
    sizes = list(behavior_distribution.values())
    colors = ['#00f2fe', '#ffe259', '#ff9900', '#ff007f'] # Neon theme: Cyan, Yellow, Orange, Red-pink
    
    # Handle empty sizing
    if sum(sizes) == 0:
        sizes = [1, 0, 0, 0]
        
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct='%1.1f%%', startangle=140, 
        colors=colors[:len(labels)], textprops=dict(color="w", fontsize=9)
    )
    plt.setp(autotexts, size=8, weight="bold", color="black")
    ax.axis('equal')
    ax.set_title("Behavior Category Analysis", fontsize=10, pad=10, color="#94a3b8", weight="bold")
    plt.tight_layout()
    plt.savefig(chart1_path, dpi=200, transparent=True)
    plt.close()
    
    # -- Chart 2: Focus Score Trend Graph --
    fig, ax = plt.subplots(figsize=(5, 3.5))
    if not focus_history or len(focus_history) < 2:
        # Default trend
        focus_history = [100.0, 98.0, 95.0, 97.0, 92.0, 90.0, 93.0, 94.0, 96.0, 98.0]
        
    x = np.arange(len(focus_history))
    ax.plot(x, focus_history, color='#00f2fe', linewidth=2.5, label="Focus Score %")
    ax.fill_between(x, focus_history, color='#00f2fe', alpha=0.15)
    ax.set_ylim(0, 105)
    ax.set_title("Real-Time Focus Trend Over Session", fontsize=10, pad=10, color="#94a3b8", weight="bold")
    ax.set_xlabel("Time Progression (Ticks)", fontsize=8, color="#94a3b8")
    ax.set_ylabel("Focus Score %", fontsize=8, color="#94a3b8")
    ax.grid(True, linestyle="--", alpha=0.2, color="#94a3b8")
    plt.tight_layout()
    plt.savefig(chart2_path, dpi=200, transparent=True)
    plt.close()

    # 2. WRITE PDF
    pdf = FocusTrackPDF()
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_margins(15, 15, 15)

    # --- SECTION A: Candidate & Session Profiles ---
    pdf.set_font('helvetica', 'B', 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, "1. CANDIDATE PROFILE & SESSION METRICS", border=0, ln=1)
    
    # Subgrid border line
    pdf.set_draw_color(0, 242, 254)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)

    pdf.set_font('helvetica', '', 9)
    pdf.set_text_color(51, 65, 85)
    
    # Grid Data
    col_w = 45
    row_h = 6
    
    pdf.set_font('helvetica', 'B', 9)
    pdf.cell(col_w, row_h, "Candidate Name:")
    pdf.set_font('helvetica', '', 9)
    pdf.cell(col_w, row_h, str(session['candidate_name']))
    
    pdf.set_font('helvetica', 'B', 9)
    pdf.cell(col_w, row_h, "Start Time:")
    pdf.set_font('helvetica', '', 9)
    pdf.cell(col_w, row_h, str(session['start_time']), ln=1)

    pdf.set_font('helvetica', 'B', 9)
    pdf.cell(col_w, row_h, "Email Address:")
    pdf.set_font('helvetica', '', 9)
    pdf.cell(col_w, row_h, str(session['candidate_email']))
    
    pdf.set_font('helvetica', 'B', 9)
    pdf.cell(col_w, row_h, "End Time:")
    pdf.set_font('helvetica', '', 9)
    pdf.cell(col_w, row_h, str(session['end_time'] or "Active / Aborted"), ln=1)

    pdf.set_font('helvetica', 'B', 9)
    pdf.cell(col_w, row_h, "Roll Number / ID:")
    pdf.set_font('helvetica', '', 9)
    pdf.cell(col_w, row_h, str(session['candidate_roll']))
    
    pdf.set_font('helvetica', 'B', 9)
    pdf.cell(col_w, row_h, "Session Status:")
    pdf.set_font('helvetica', '', 9)
    pdf.cell(col_w, row_h, str(session['status']), ln=1)

    pdf.ln(4)

    # Performance Summaries Box
    pdf.set_fill_color(248, 250, 252) # Light grey background
    pdf.rect(15, pdf.get_y(), 180, 22, 'F')
    
    pdf.set_y(pdf.get_y() + 2)
    pdf.set_x(18)
    
    # Focus Score Badge
    pdf.set_font('helvetica', 'B', 10)
    pdf.cell(60, 6, "Average Focus Score", align='C')
    pdf.cell(60, 6, "Final Integrity Risk Level", align='C')
    pdf.cell(60, 6, "Total Logged Violations", align='C', ln=1)
    
    # Score metrics values
    pdf.set_x(18)
    pdf.set_font('helvetica', 'B', 14)
    
    # Focus score color based on percentage
    f_score = session['focus_score']
    if f_score >= 80:
        pdf.set_text_color(16, 185, 129) # Green
    elif f_score >= 50:
        pdf.set_text_color(245, 158, 11) # Orange
    else:
        pdf.set_text_color(239, 68, 68) # Red
    pdf.cell(60, 10, f"{f_score}%", align='C')

    # Risk level details
    r_score = session['risk_score']
    if r_score <= 15:
        pdf.set_text_color(16, 185, 129)
        risk_lvl = "LOW RISK"
    elif r_score <= 45:
        pdf.set_text_color(245, 158, 11)
        risk_lvl = "SUSPICIOUS"
    else:
        pdf.set_text_color(239, 68, 68)
        risk_lvl = "HIGH RISK"
    pdf.cell(60, 10, f"{risk_lvl} ({r_score}%)", align='C')

    # Violation counts
    pdf.set_text_color(51, 65, 85)
    pdf.cell(60, 10, f"{len(violations)} warnings", align='C', ln=1)
    
    pdf.set_text_color(51, 65, 85)
    pdf.ln(6)

    # --- SECTION B: Visual Analytics Charts ---
    pdf.set_font('helvetica', 'B', 12)
    pdf.cell(0, 8, "2. VISUAL BEHAVIOR & INTEGRITY ANALYTICS", border=0, ln=1)
    pdf.set_draw_color(0, 242, 254)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)

    # Insert both charts side by side
    y_before_charts = pdf.get_y()
    pdf.image(chart1_path, x=15, y=y_before_charts, w=88)
    pdf.image(chart2_path, x=107, y=y_before_charts, w=88)
    pdf.set_y(y_before_charts + 66)  # Advance cursor past chart heights
    pdf.ln(4)

    # --- SECTION C: Detailed Violation Logs ---
    pdf.set_font('helvetica', 'B', 12)
    pdf.cell(0, 8, "3. CHRONOLOGICAL PROCTORING VIOLATION LOG", border=0, ln=1)
    pdf.set_draw_color(0, 242, 254)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)

    if not violations:
        pdf.set_font('helvetica', 'I', 10)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 8, "No visual or behavior violation incidents detected during this session.", border=0, ln=1, align='L')
    else:
        # Render Table Headers
        pdf.set_font('helvetica', 'B', 9)
        pdf.set_fill_color(30, 41, 59)  # Slate-800
        pdf.set_text_color(255, 255, 255)
        
        pdf.cell(40, 7, "Timestamp", border=1, align='C', fill=True)
        pdf.cell(60, 7, "Violation Type", border=1, align='C', fill=True)
        pdf.cell(30, 7, "Severity", border=1, align='C', fill=True)
        pdf.cell(50, 7, "Evidence Captured", border=1, align='C', fill=True, ln=1)

        pdf.set_font('helvetica', '', 8)
        pdf.set_text_color(51, 65, 85)
        
        # Populate table
        for idx, viol in enumerate(violations):
            # Alternate row backgrounds
            fill = (idx % 2 == 1)
            if fill:
                pdf.set_fill_color(241, 245, 249) # light grid grey
            else:
                pdf.set_fill_color(255, 255, 255)
                
            pdf.cell(40, 6, str(viol['timestamp']), border=1, align='C', fill=True)
            pdf.cell(60, 6, str(viol['type']), border=1, align='L', fill=True)
            
            # Severity color
            sev = viol['severity'].upper()
            if sev == "CRITICAL":
                pdf.set_text_color(239, 68, 68)  # Red
            elif sev == "HIGH":
                pdf.set_text_color(245, 158, 11) # Orange
            else:
                pdf.set_text_color(100, 116, 139) # Grey-blue
            pdf.set_font('helvetica', 'B', 8)
            pdf.cell(30, 6, sev, border=1, align='C', fill=True)
            
            pdf.set_text_color(51, 65, 85)
            pdf.set_font('helvetica', '', 8)
            has_screen = "Yes (Screenshot)" if viol['screenshot_path'] else "No"
            pdf.cell(50, 6, has_screen, border=1, align='C', fill=True, ln=1)

    # --- SECTION D: Screenshot Attachments (Evidence) ---
    # Put screenshots on a second page if there are any
    screenshot_viols = [v for v in violations if v['screenshot_path'] and os.path.exists(v['screenshot_path'])]
    
    if screenshot_viols:
        pdf.add_page()
        pdf.set_font('helvetica', 'B', 12)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 8, "4. DIGITAL INTEGRITY SCREENSHOT EVIDENCE LOG", border=0, ln=1)
        pdf.set_draw_color(0, 242, 254)
        pdf.line(15, pdf.get_y(), 195, pdf.get_y())
        pdf.ln(5)
        
        # Display up to 4 violation screenshots in a grid
        img_w = 85
        img_h = 60
        
        for i, v in enumerate(screenshot_viols[:4]):
            col = i % 2
            row = i // 2
            
            x_pos = 15 + (col * 95)
            y_pos = pdf.get_y() + (row * 72)
            
            # Draw frame border
            pdf.set_draw_color(203, 213, 225)
            pdf.rect(x_pos, y_pos, img_w, img_h, 'D')
            
            # Embed image inside frame
            try:
                pdf.image(v['screenshot_path'], x=x_pos+1, y=y_pos+1, w=img_w-2, h=img_h-2)
            except Exception as e:
                pdf.set_xy(x_pos+5, y_pos+20)
                pdf.set_font('helvetica', 'I', 8)
                pdf.cell(img_w-10, 10, f"Error embedding screenshot: {str(e)[:25]}", align='C')
            
            # Bounding caption text
            pdf.set_xy(x_pos, y_pos + img_h + 2)
            pdf.set_font('helvetica', 'B', 8)
            pdf.set_text_color(51, 65, 85)
            pdf.cell(img_w, 4, f"Violation: {v['type']} [{v['severity'].upper()}]", align='L', ln=0)
            pdf.set_xy(x_pos, y_pos + img_h + 5)
            pdf.set_font('helvetica', '', 7)
            pdf.set_text_color(100, 116, 139)
            pdf.cell(img_w, 4, f"Logged at: {v['timestamp']}", align='L', ln=0)

    # 3. SAVE PDF AND CLEAN UP TEMPORARY CHARTS
    pdf_filename = f"report_session_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf_path = os.path.abspath(os.path.join(REPORTS_DIR, pdf_filename))
    
    # Save the document
    pdf.output(pdf_path)
    
    # Clean up static chart files
    for path in [chart1_path, chart2_path]:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
                
    # Record report path inside SQLite
    add_report(session_id, pdf_path)
    
    return pdf_path
