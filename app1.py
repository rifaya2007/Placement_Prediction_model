import streamlit as st
import pandas as pd
import sqlite3
import hashlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Robust check for IMBLearn / SMOTE package presence
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

from catboost import CatBoostClassifier

# ==========================================
# PAGE CONFIGURATION (RESPONSIVE ENGINE)
# ==========================================
st.set_page_config(
    page_title="Pro-Career | Campus Placement Analytics", 
    page_icon="🎓", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
if "logged_in" not in st.session_state: st.session_state.logged_in = False
if "username" not in st.session_state: st.session_state.username = ""
if "banner_notification" not in st.session_state: st.session_state.banner_notification = None
if "app_step" not in st.session_state: st.session_state.app_step = "upload"
if "trained_model" not in st.session_state: st.session_state.trained_model = None
if "label_encoders" not in st.session_state: st.session_state.label_encoders = {}
if "feature_names" not in st.session_state: st.session_state.feature_names = []
if "summary_stats" not in st.session_state: st.session_state.summary_stats = {}
if "prediction_result" not in st.session_state: st.session_state.prediction_result = None

# ==========================================
# PLACEMENT RISK / SUCCESS GRADIENT MAPPING
# ==========================================
bg_img_url = "https://images.unsplash.com/photo-1523240795612-9a054b0db644?q=80&w=1920&auto=format&fit=crop"
accent_color = "#00f2fe" 
hover_color = "#4facfe"
glow_shadow = "rgba(0, 242, 254, 0.25)"

if st.session_state.app_step == "input" and st.session_state.prediction_result is not None:
    if st.session_state.prediction_result.get("placement_val") == 1:
        # Success state - Vibrant Green
        bg_img_url = "https://images.unsplash.com/photo-1541339907198-e08756dedf3f?q=80&w=1920&auto=format&fit=crop"
        accent_color = "#00ffaa" 
        hover_color = "#33ffbb"
        glow_shadow = "rgba(0, 255, 170, 0.35)"
    else:
        # Risk state - Warning Amber/Red
        bg_img_url = "https://images.unsplash.com/photo-1507537297725-24a1c029d3ca?q=80&w=1920&auto=format&fit=crop"
        accent_color = "#ffaa00" 
        hover_color = "#ffbb33"
        glow_shadow = "rgba(255, 170, 0, 0.35)"

# Responsive CSS Engine Injector
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght=300;400;500;600;700;800&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
    background-image: linear-gradient(rgba(11, 11, 28, 0.65), rgba(11, 11, 28, 0.65)), url("{bg_img_url}") !important;
    background-size: cover !important;
    background-position: center center !important;
    background-repeat: no-repeat !important;
    background-attachment: fixed !important;
    transition: background-image 0.5s cubic-bezier(0.4, 0, 0.2, 1) !important;
}}

html, body, [data-testid="stAppViewContainer"] {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #f8fafc;
}}

[data-testid="stMainBlockContainer"] {{
    background-color: rgba(9, 9, 22, 0.86) !important;
    backdrop-filter: blur(20px) !important;
    padding: 2.5rem !important;
    border-radius: 24px !important;
    margin-top: 2rem !important;
    box-shadow: 0 25px 60px rgba(0,0,0,0.8) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    max-width: 1350px !important;
    width: 92% !important;
}}

@media screen and (max-width: 768px) {{
    [data-testid="stMainBlockContainer"] {{
        width: 100% !important;
        padding: 1.25rem !important;
        border-radius: 0px !important;
    }}
    .kpi-container {{ flex-direction: column !important; }}
}}

[data-testid="stVerticalBlock"], [data-testid="stForm"] {{
    background-color: transparent !important;
    border: none !important;
    padding: 0 !important;
}}

[data-testid="stSidebar"] {{
    background-color: rgba(5, 5, 12, 0.9) !important;
    backdrop-filter: blur(25px) !important;
}}

.main-title {{
    font-size: 3.4rem;
    font-weight: 800;
    color: {accent_color};
    text-align: center;
    text-shadow: 0px 4px 25px {glow_shadow};
}}

.sub-title {{
    color: #94a3b8;
    text-align: center;
    font-size: 1.15rem;
    margin-bottom: 2.5rem;
}}

.glass-card {{
    background: rgba(25, 25, 50, 0.35);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 18px;
    padding: 24px;
    margin-bottom: 20px;
}}

.kpi-container {{
    display: flex;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 25px;
}}
.kpi-box {{
    flex: 1;
    background: rgba(7, 7, 16, 0.9);
    border-left: 4px solid {accent_color};
    padding: 22px;
    border-radius: 14px;
}}
.kpi-val {{ font-size: 2.3rem; font-weight: 800; color: #ffffff; }}
.kpi-lbl {{ font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; }}

.stButton > button {{
    width: 100%;
    border-radius: 14px !important;
    height: 50px;
    font-weight: 700 !important;
    background-color: {accent_color} !important;
    color: #04060d !important;
    box-shadow: 0 4px 20px {glow_shadow} !important;
}}
.stButton > button:hover {{
    background-color: {hover_color} !important;
}}
</style>
""", unsafe_allow_html=True)

# ==========================================
# DATABASE SETTING & SYSTEM FUNCTIONS
# ==========================================
def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode('utf-8')).hexdigest()

conn = sqlite3.connect("placement_database.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute("CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE, password TEXT)")
cursor.execute("""
CREATE TABLE IF NOT EXISTS predictions(
    id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, gender TEXT, ssc_p REAL, ssc_b TEXT,
    hsc_p REAL, hsc_b TEXT, hsc_s TEXT, degree_p REAL, degree_t TEXT, workex TEXT, etest_p REAL,
    specialisation TEXT, mba_p REAL, prediction TEXT
)
""")
conn.commit()

# =====================================
# AUTHENTICATION SCREEN
# =====================================
if not st.session_state.logged_in:
    st.markdown('<div class="main-title">🎓 ProCareer Portal</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Predictive Intelligence Infrastructure for Campus Placement Selection Management</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        tabs = st.tabs(["🔐 Security Access", "📝 Registration System"])
        
        with tabs[0]:
            user_in = st.text_input("Username Identifier", key="lin_user")
            pass_in = st.text_input("Access Security Key", type="password", key="lin_pass")
            if st.button("Authenticate Identity", key="btn_login"):
                res = cursor.execute("SELECT * FROM users WHERE username=? AND password=?", (user_in, hash_password(pass_in))).fetchone()
                if res:
                    st.session_state.logged_in = True
                    st.session_state.username = user_in
                    st.session_state.banner_notification = None
                    st.rerun()
                else:
                    st.error("Access Denied: Invalid configuration parameters.")
                    
        with tabs[1]:
            new_user = st.text_input("Configure New Username", key="reg_user")
            new_pass = st.text_input("Configure Security Key", type="password", key="reg_pass")
            if st.button("Provision Account", key="btn_reg"):
                if not new_user.strip() or not new_pass.strip():
                    st.error("Structural validation fault: Empty strings.")
                else:
                    try:
                        cursor.execute("INSERT INTO users (username, password) VALUES (?,?)", (new_user, hash_password(new_pass)))
                        conn.commit()
                        st.success("Account provisioned successfully. Move to access node.")
                    except sqlite3.IntegrityError:
                        st.error("Identity collision: Unique username allocated.")
        st.markdown('</div>', unsafe_allow_html=True)

# =====================================
# PRIMARY ANALYTICS NODE ACTIVE
# =====================================
else:
    st.markdown(f'<div class="main-title">🎓 ProCareer Analytics Hub</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-title">Operational Node Active &mdash; Welcome, <b>{st.session_state.username}</b></div>', unsafe_allow_html=True)
    
    if st.sidebar.button("🚪 Terminate Session"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.session_state.app_step = "upload"
        st.session_state.trained_model = None
        st.session_state.prediction_result = None
        st.rerun()

    if st.session_state.app_step == "upload":
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📁 Primary Matrix Compilation (CSV Ingestion)")
        up_file = st.file_uploader("Drop target analytics record sheet below (placement.csv)", type=["csv"])
        st.markdown('</div>', unsafe_allow_html=True)
        
        if up_file:
            df = pd.read_csv(up_file)
            df.columns = df.columns.str.strip().str.lower()
            column_mapping = {col: col for col in df.columns}
            
            # Match strict layout requirements from placement.csv
            required_lower = ["gender", "ssc_p", "ssc_b", "hsc_p", "hsc_b", "hsc_s", "degree_p", "degree_t", "workex", "etest_p", "specialisation", "mba_p", "status"]
            missing_cols = [c for c in required_lower if c not in column_mapping]
            
            if missing_cols:
                st.error(f"Ingestion validation breakdown: Missing columns {missing_cols}")
            else:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.subheader("📊 Ingested Dataset Properties (Console Matrix Output)")
                
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**FIRST 5 ROWS**")
                    st.dataframe(df.head())
                with c2:
                    st.markdown("**MISSING VALUES LOG**")
                    st.dataframe(df.isnull().sum().to_frame(name="Missing Elements Count"))
                st.markdown('</div>', unsafe_allow_html=True)

                if st.session_state.trained_model is None:
                    with st.spinner("Processing deep network layers via CatBoost cycles..."):
                        # Clean unwanted variables during training execution
                        if "sl_no" in df.columns: df.drop("sl_no", axis=1, inplace=True)
                        if "salary" in df.columns: df.drop("salary", axis=1, inplace=True)
                        
                        # Dynamically process categorical values
                        categorical_cols = ["gender", "ssc_b", "hsc_b", "hsc_s", "degree_t", "workex", "specialisation"]
                        encoders = {}
                        for col in categorical_cols:
                            le = LabelEncoder()
                            df[col] = le.fit_transform(df[col].astype(str))
                            encoders[col] = le
                        
                        # Map Target Status to Binary Matrix
                        df["status"] = df["status"].map({"Placed": 1, "Not Placed": 0}).astype(int)
                        
                        X = df.drop("status", axis=1)
                        y = df["status"]
                        
                        st.session_state.feature_names = list(X.columns)
                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
                        
                        # Apply class balance handling based on SMOTE availability fallback
                        if HAS_SMOTE:
                            X_train_smote, y_train_smote = SMOTE(random_state=42).fit_resample(X_train, y_train)
                            model = CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, verbose=0).fit(X_train_smote, y_train_smote)
                        else:
                            model = CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, auto_class_weights='Balanced', verbose=0).fit(X_train, y_train)
                        
                        predictions = model.predict(X_test)
                        accuracy = accuracy_score(y_test, predictions)
                        rep_text = classification_report(y_test, predictions)
                        cm_matrix = confusion_matrix(y_test, predictions)
                        
                        # --- COMPLETE DIRECT STANDALONE CONSOLE MIRRORING ---
                        print("\n" + "="*50)
                        print("FIRST 5 ROWS")
                        print(df.head())
                        print("\nDATASET SHAPE")
                        print(df.shape)
                        print("\nMISSING VALUES")
                        print(df.isnull().sum())
                        print("\nMODEL TRAINING COMPLETED")
                        print("\nACCURACY")
                        print(f"{round(accuracy * 100, 2)} %")
                        print("\nCLASSIFICATION REPORT")
                        print(rep_text)
                        print("\nCONFUSION MATRIX")
                        print(cm_matrix)
                        print("="*50 + "\n")
                        
                        st.session_state.trained_model = model
                        st.session_state.label_encoders = encoders
                        st.session_state.summary_stats = {
                            "rows": df.shape[0], 
                            "features": df.shape[1], 
                            "score": round(accuracy * 100, 2),
                            "report": rep_text,
                            "cm": cm_matrix
                        }

                s = st.session_state.summary_stats
                st.markdown(f"""
                <div class="kpi-container">
                    <div class="kpi-box"><div class="kpi-val">{s['rows']}</div><div class="kpi-lbl">DATASET SHAPE (ROWS)</div></div>
                    <div class="kpi-box"><div class="kpi-val">{s['features']}</div><div class="kpi-lbl">DATASET SHAPE (COLUMNS)</div></div>
                    <div class="kpi-box"><div class="kpi-val">{s['score']}%</div><div class="kpi-lbl">ACCURACY INDEX</div></div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.subheader("📊 Engine Classification Diagnostics")
                
                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.markdown("**CLASSIFICATION REPORT**")
                    st.text(s["report"])
                with col_m2:
                    st.markdown("**CONFUSION MATRIX VISUALIZATION**")
                    fig, ax = plt.subplots(figsize=(5, 3.5))
                    sns.heatmap(s["cm"], annot=True, fmt="d", cmap="Blues", ax=ax)
                    fig.patch.set_alpha(0.0)
                    ax.set_facecolor("none")
                    ax.tick_params(colors="white")
                    ax.xaxis.label.set_color("white")
                    ax.yaxis.label.set_color("white")
                    st.pyplot(fig)
                st.markdown('</div>', unsafe_allow_html=True)
                
            if st.button("⚡ Initialize Vector Prediction Stage"):
                st.session_state.app_step = "input"
                st.rerun()

    elif st.session_state.app_step == "input":
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🧠 Custom Vector Variable Parameters Configuration")
        
        encoders = st.session_state.label_encoders
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender Demographic", list(encoders["gender"].classes_))
            ssc_p = st.slider("10th Grade Secondary Percentage (SSC %)", 0.0, 100.0, 65.0)
            ssc_b = st.selectbox("10th Grade Board of Education", list(encoders["ssc_b"].classes_))
            hsc_p = st.slider("12th Grade Higher Secondary Percentage (HSC %)", 0.0, 100.0, 65.0)
        with col2:
            hsc_b = st.selectbox("12th Grade Board of Education", list(encoders["hsc_b"].classes_))
            hsc_s = st.selectbox("12th Grade Stream Specialization", list(encoders["hsc_s"].classes_))
            degree_p = st.slider("Undergraduate Degree Percentage (Degree %)", 0.0, 100.0, 65.0)
            degree_t = st.selectbox("Undergraduate Degree Field Type", list(encoders["degree_t"].classes_))
        with col3:
            workex = st.selectbox("Prior Professional Work Experience", list(encoders["workex"].classes_))
            etest_p = st.slider("Employability Aptitude Test Score (E-Test %)", 0.0, 100.0, 65.0)
            specialisation = st.selectbox("Postgraduate MBA Specialization Focus", list(encoders["specialisation"].classes_))
            mba_p = st.slider("Postgraduate MBA Percentage (MBA %)", 0.0, 100.0, 65.0)
        st.markdown('</div>', unsafe_allow_html=True)
            
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            if st.button("🔍 Run Prediction Engine"):
                # Clean structural conversions 
                gender_encoded = encoders["gender"].transform([gender])[0]
                ssc_b_encoded = encoders["ssc_b"].transform([ssc_b])[0]
                hsc_b_encoded = encoders["hsc_b"].transform([hsc_b])[0]
                hsc_s_encoded = encoders["hsc_s"].transform([hsc_s])[0]
                degree_t_encoded = encoders["degree_t"].transform([degree_t])[0]
                workex_encoded = encoders["workex"].transform([workex])[0]
                specialisation_encoded = encoders["specialisation"].transform([specialisation])[0]
                
                # Assemble matrix ensuring exact order consistency with training features
                input_data = pd.DataFrame({
                    "gender": [gender_encoded], "ssc_p": [ssc_p], "ssc_b": [ssc_b_encoded], "hsc_p": [hsc_p],
                    "hsc_b": [hsc_b_encoded], "hsc_s": [hsc_s_encoded], "degree_p": [degree_p], 
                    "degree_t": [degree_t_encoded], "workex": [workex_encoded], "etest_p": [etest_p],
                    "specialisation": [specialisation_encoded], "mba_p": [mba_p]
                })
                input_data = input_data[st.session_state.feature_names]
                
                prediction = st.session_state.trained_model.predict(input_data)[0]
                probability = st.session_state.trained_model.predict_proba(input_data)[0]
                confidence = round(max(probability) * 100, 2)
                    
                result_text = "🎉 Highly Likely to be PLACED" if prediction == 1 else "⚠️ Placement Risk Variant Detected"
                
                # Live query inference tracing console output logging
                print("\n" + "~"*50)
                print("===== CAMPUS PLACEMENT PREDICTION RESULT =====")
                print(f"Candidate Profile context: Gender={gender}, Degree%={degree_p}, WorkEx={workex}, MBA%={mba_p}")
                print(f"Prediction Output Evaluation: {result_text}")
                print(f"Confidence Level: {confidence}%")
                print("~"*50 + "\n")

                st.session_state.prediction_result = {
                    "text": result_text, "confidence": confidence, "placement_val": int(prediction),
                    "raw_probabilities": { "Unplaced Status (Class 0)": f"{round(probability[0]*100, 2)}%", "Placed Status (Class 1)": f"{round(probability[1]*100, 2)}%" }
                }
                
                cursor.execute("""
                    INSERT INTO predictions (username, gender, ssc_p, ssc_b, hsc_p, hsc_b, hsc_s, degree_p, degree_t, workex, etest_p, specialisation, mba_p, prediction) 
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (st.session_state.username, gender, ssc_p, ssc_b, hsc_p, hsc_b, hsc_s, degree_p, degree_t, workex, etest_p, specialisation, mba_p, result_text))
                conn.commit()
                st.rerun()
                
        with col_b2:
            if st.button("⬅️ Clear Workspace Frame"):
                st.session_state.app_step = "upload"
                st.session_state.prediction_result = None
                st.rerun()
                
        if st.session_state.prediction_result:
            res = st.session_state.prediction_result
            
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown(f"### Diagnostic Breakdown Summary Output")
            if res['placement_val'] == 1:
                st.success(f"### {res['text']}")
            else:
                st.error(f"### {res['text']}")
                
            st.metric(label="Model Predictive Evaluation Certainty Index", value=f"{res['confidence']}%")
            st.write("#### Engine Probability Arrays Configuration Matrix:")
            st.json(res['raw_probabilities'])
            st.markdown('</div>', unsafe_allow_html=True)