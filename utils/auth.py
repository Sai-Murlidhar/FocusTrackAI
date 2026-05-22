import streamlit as st

# Default admin credentials (for testing and evaluation)
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"

def check_credentials(username, password):
    """Verifies admin login credentials."""
    return username == ADMIN_USERNAME and password == ADMIN_PASSWORD

def init_session_state():
    """Initializes the authentication variables in streamlit session state."""
    if "admin_logged_in" not in st.session_state:
        st.session_state["admin_logged_in"] = False

def login(username, password):
    """Attempts to log in the admin user."""
    if check_credentials(username, password):
        st.session_state["admin_logged_in"] = True
        return True
    return False

def logout():
    """Logs out the admin user."""
    st.session_state["admin_logged_in"] = False

def is_logged_in():
    """Checks if the admin is logged in."""
    init_session_state()
    return st.session_state["admin_logged_in"]

def render_login_form():
    """Renders a visually matching dark-theme login form."""
    st.markdown("""
        <div style="text-align: center; margin-bottom: 2rem;">
            <h2 style="color: #00f2fe; margin-bottom: 0.5rem; font-weight: 700; letter-spacing: 1px;">FOCUSTRACK AI ADMIN</h2>
            <p style="color: #94a3b8; font-size: 0.9rem;">Enterprise Remote Assessment & Proctoring System</p>
        </div>
    """, unsafe_allow_html=True)
    
    with st.form("admin_login_form"):
        username = st.text_input("Administrator Username", placeholder="e.g., admin")
        password = st.text_input("Security Key / Password", type="password", placeholder="e.g., admin123")
        submit = st.form_submit_button("Authenticate System Access", use_container_width=True)
        
        if submit:
            if login(username, password):
                st.success("Access Granted. Re-routing dashboard...")
                st.rerun()
            else:
                st.error("Invalid credentials. System access denied.")
