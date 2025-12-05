import os
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt

from src.utils import ensure_dirs, DATA_DIR, MODELS_DIR
from src.data_prep import clean_text

SEED = 42
LABELS = ["Polite", "Rude", "Neutral", "Sarcastic"]

st.set_page_config(page_title="Attitude Detector", page_icon="💬", layout="wide")

# Custom CSS for better UI
st.markdown("""
<style>
    .main { padding: 2rem; }
    .stButton > button { width: 100%; background-color: #4CAF50; color: white; font-weight: bold; }
    .stButton > button:hover { background-color: #45a049; }
    h1 { text-align: center; color: #2c3e50; }
    h2 { color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 10px; }
</style>
""", unsafe_allow_html=True)

st.title("💬 Attitude Detector")
st.markdown("---")
st.markdown("**Classify chat messages into:** Polite | Rude | Neutral | Sarcastic")

ensure_dirs()

# Load model and vectorizer
@st.cache_resource
def load_model():
    vec_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
    model_path = os.path.join(MODELS_DIR, 'best_model.joblib')
    scaler_path = os.path.join(MODELS_DIR, 'numeric_scaler.joblib')
    
    try:
        vectorizer = joblib.load(vec_path)
        scaler = joblib.load(scaler_path)
        model = joblib.load(model_path)
        return vectorizer, scaler, model
    except Exception as e:
        return None, None, None

vectorizer, scaler, model = load_model()

if model is None:
    st.error("❌ Model not found. Please ensure trained models are in the `models/` folder.")
    st.stop()

st.success("✓ Model loaded successfully!")

# Transform helper
def transform_texts(texts):
    from src.data_prep import generate_engineered_features
    import scipy.sparse as sp
    X_tfidf = vectorizer.transform(texts)
    numeric = generate_engineered_features(pd.Series(texts))
    numeric_scaled = scaler.transform(numeric)
    return sp.hstack([X_tfidf, numeric_scaled])

st.markdown("---")

# ===== SINGLE MESSAGE PREDICTION =====
st.header("🔍 Single Message Prediction")
user_text = st.text_area(
    "Enter a chat message:",
    "This is really helpful, thank you!",
    height=100
)

if st.button("🎯 Predict Attitude", key="single_pred"):
    if user_text.strip():
        text_clean = clean_text(user_text)
        X = transform_texts([text_clean])
        pred = model.predict(X)[0]
        
        # Create two columns for result
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Predicted Label")
            # Color-code based on prediction
            colors = {
                "Polite": "🟢", "Rude": "🔴", "Neutral": "🟡", "Sarcastic": "🟣"
            }
            st.markdown(f"### {colors.get(pred, '❓')} {pred}")
        
        with col2:
            st.subheader("Confidence")
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(X)[0]
                max_prob = max(probs) * 100
                st.markdown(f"### {max_prob:.1f}%")
        
        # Show probabilities for all classes
        st.subheader("Class Probabilities")
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(X)[0]
            prob_df = pd.DataFrame({
                'Class': model.classes_,
                'Probability': probs,
                'Percentage': probs * 100
            }).sort_values('Probability', ascending=False)
            
            st.dataframe(prob_df.reset_index(drop=True), hide_index=True, use_container_width=True)
            
            # Visualize probabilities
            fig, ax = plt.subplots(figsize=(8, 4))
            colors_list = ['#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
            bars = ax.barh(prob_df['Class'], prob_df['Percentage'], color=colors_list)
            ax.set_xlabel('Probability (%)', fontsize=12, fontweight='bold')
            ax.set_title('Prediction Probabilities', fontsize=14, fontweight='bold')
            ax.set_xlim(0, 100)
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', 
                       ha='left', va='center', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
        
        # Show top contributing features (for LR)
        if hasattr(model, 'coef_'):
            st.subheader("📊 Top Contributing Features")
            feature_names = list(vectorizer.get_feature_names_out())
            label_idx = list(model.classes_).index(pred)
            coefs = model.coef_[label_idx]
            
            top_idx = np.argsort(coefs)[-10:][::-1]
            top_feats = [(feature_names[i], float(coefs[i])) for i in top_idx]
            
            feat_df = pd.DataFrame(top_feats, columns=['Feature', 'Weight']).reset_index(drop=True)
            st.dataframe(feat_df, hide_index=True, use_container_width=True)
    else:
        st.warning("Please enter a message to classify.")

st.markdown("---")

# ===== BATCH PREDICTION =====
st.header("📁 Batch Prediction (CSV)")
st.markdown("Upload a CSV file with a `text` column to get predictions for multiple messages at once.")

batch_file = st.file_uploader("Upload CSV", type=['csv'], accept_multiple_files=False, key='batch')

if batch_file is not None and st.button("⚡ Process Batch", key="batch_pred"):
    try:
        dfb = pd.read_csv(batch_file)
        
        if 'text' not in dfb.columns:
            st.error("❌ CSV must contain a 'text' column.")
        else:
            dfb['text_clean'] = dfb['text'].astype(str).map(clean_text)
            Xb = transform_texts(dfb['text_clean'].tolist())
            dfb['predicted_label'] = model.predict(Xb)
            
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(Xb)
                dfb['confidence'] = np.max(probs, axis=1) * 100
            
            st.success(f"✓ Processed {len(dfb)} messages!")
            st.dataframe(dfb[['text', 'predicted_label', 'confidence']], use_container_width=True)
            
            # Download results
            csv_buf = io.StringIO()
            dfb[['text', 'predicted_label', 'confidence']].to_csv(csv_buf, index=False)
            st.download_button(
                label="📥 Download Results",
                data=csv_buf.getvalue(),
                file_name="attitude_predictions.csv",
                mime="text/csv"
            )
    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")

st.markdown("---")

# ===== DIAGNOSTICS =====
st.header("📈 Model Diagnostics")

# Load dataset info
try:
    data_path = os.path.join(DATA_DIR, 'attitude_dataset_1000.csv')
    df_info = pd.read_csv(data_path)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Samples", len(df_info))
    with col2:
        st.metric("Classes", len(df_info['label'].unique()))
    with col3:
        st.metric("Avg Text Length", f"{df_info['text'].astype(str).map(len).mean():.0f} chars")
    with col4:
        st.metric("Model Type", "LogisticRegression" if 'lr' in model.__class__.__name__.lower() else model.__class__.__name__)
    
    # Class distribution
    st.subheader("Dataset Distribution")
    class_counts = df_info['label'].value_counts().sort_index()
    
    fig, ax = plt.subplots(figsize=(8, 5))
    colors_pie = ['#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
    wedges, texts, autotexts = ax.pie(
        class_counts.values,
        labels=class_counts.index,
        autopct='%1.1f%%',
        colors=colors_pie,
        startangle=90
    )
    ax.set_title('Class Distribution in Training Data', fontsize=12, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    
except Exception as e:
    st.warning(f"Could not load dataset info: {e}")

st.markdown("---")
st.markdown("<div style='text-align: center; color: #7f8c8d; margin-top: 2rem;'>Built with ❤️ using Streamlit | Attitude Detection System</div>", unsafe_allow_html=True)
