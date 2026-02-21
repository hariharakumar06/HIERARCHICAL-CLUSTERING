# ==========================================
# Hierarchical Clustering - Iris Segmentation
# ==========================================

import streamlit as st
import numpy as np
import joblib
import time

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Iris Clustering Pro",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------
# Premium Styling
# -----------------------------
st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        color: #ffffff;
    }
    
    /* Glassmorphism Container */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 30px;
        margin-bottom: 25px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    /* Headers */
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    .main-title {
        background: linear-gradient(90deg, #00d2ff 0%, #3a7bd5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .sub-title {
        color: #a0a0a0;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 3rem;
    }
    
    /* Custom Inputs */
    div[data-baseweb="input"] {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border-radius: 10px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }
    
    /* Prediction Button */
    .stButton>button {
        background: linear-gradient(90deg, #00d2ff 0%, #3a7bd5 100%);
        color: white;
        height: 55px;
        width: 100%;
        border-radius: 12px;
        font-size: 20px;
        font-weight: 600;
        border: none;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
        box-shadow: 0 4px 15px rgba(0, 210, 255, 0.3);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 210, 255, 0.5);
        background: linear-gradient(90deg, #00e4ff 0%, #4a8be5 100%);
    }
    
    /* Result Cards */
    .result-card {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        margin-top: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .cluster-0 { background: rgba(46, 213, 115, 0.1); border-color: #2ed573; }
    .cluster-1 { background: rgba(255, 165, 2, 0.1); border-color: #ffa502; }
    .cluster-2 { background: rgba(255, 71, 87, 0.1); border-color: #ff4757; }
    
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Header
# -----------------------------
st.markdown('<h1 class="main-title">Iris Intelligence</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Advanced Hierarchical Clustering for Iris Segmentation</p>', unsafe_allow_html=True)

# -----------------------------
# Load Models
# -----------------------------
@st.cache_resource
def load_resources():
    scaler = joblib.load("iris_scaler.pkl")
    centroids = np.load("cluster_centroids.npy")
    return scaler, centroids

try:
    scaler, centroids = load_resources()
except Exception as e:
    st.error(f"Error loading model resources: {e}")
    st.stop()

# -----------------------------
# Main Content
# -----------------------------
with st.container():
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    
    st.subheader("🌸 Flower Measurements")
    st.write("Enter the dimensions of the Iris flower below for automated cluster assignment.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        sepal_length = st.number_input("Sepal Length (cm)", value=5.1, format="%.1f", help="Length of the sepal in centimeters")
        sepal_width = st.number_input("Sepal Width (cm)", value=3.5, format="%.1f", help="Width of the sepal in centimeters")
    
    with col2:
        petal_length = st.number_input("Petal Length (cm)", value=1.4, format="%.1f", help="Length of the petal in centimeters")
        petal_width = st.number_input("Petal Width (cm)", value=0.2, format="%.1f", help="Width of the petal in centimeters")
    
    st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# Prediction Logic
# -----------------------------
if st.button("Perform Intelligent Segmentation"):
    with st.spinner("Analyzing floral characteristics..."):
        time.sleep(1) # Aesthetic delay
        
        input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        scaled_input = scaler.transform(input_data)
        
        distances = np.linalg.norm(centroids - scaled_input, axis=1)
        cluster = int(np.argmin(distances))
        
        # Result Presentation
        st.markdown(f'<div class="glass-card result-card cluster-{cluster}">', unsafe_allow_html=True)
        st.subheader("Analysis Complete")
        st.markdown(f"### Assigned Cluster: **{cluster}**")
        
        if cluster == 0:
            st.markdown('<p style="color: #2ed573; font-size: 1.2rem;">Identified as Characteristics of <strong>Iris Setosa</strong></p>', unsafe_allow_html=True)
            st.info("Setosa flowers typically have smaller petals and wider sepals compared to other species.")
        elif cluster == 1:
            st.markdown('<p style="color: #ffa502; font-size: 1.2rem;">Identified as Characteristics of <strong>Iris Versicolor</strong></p>', unsafe_allow_html=True)
            st.warning("Versicolor flowers represent the middle ground in dimensions within the Iris dataset.")
        else:
            st.markdown('<p style="color: #ff4757; font-size: 1.2rem;">Identified as Characteristics of <strong>Iris Virginica</strong></p>', unsafe_allow_html=True)
            st.error("Virginica flowers are generally characterized by the largest petals and sepals.")
            
        st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# Sidebar/Footer Info
# -----------------------------
with st.expander("Technical Overview"):
    st.write("""
        This application utilizes **Agglomerative Hierarchical Clustering**, a bottom-up approach where each observation starts in its own cluster, and pairs of clusters are merged as one moves up the hierarchy. 
        The distance between a new sample and the established cluster centroids is used to determine the most likely assignment.
    """)