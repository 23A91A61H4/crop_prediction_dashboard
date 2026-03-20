import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

st.set_page_config(
    page_title="Crop Prediction Dashboard",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ ✅ ADDED FIX FUNCTION ------------------
def fix_input(df, expected_cols):
    df = df.copy()
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0
    return df[expected_cols]
# ---------------------------------------------------------

# Custom CSS for Modern UI
st.markdown("""
<style>
    .stApp { background-color: #0f172a; color: #f8fafc; }
    h1, h2, h3, h4 { color: #f8fafc !important; }
    .prediction-box {
        padding: 24px;
        border-radius: 12px;
        background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
        color: white;
        margin: 20px 0;
        text-align: center;
    }
    .confidence-box {
        padding: 24px;
        border-radius: 12px;
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        margin: 20px 0;
        text-align: center;
    }
    .stButton>button {
        background-color: #22c55e !important;
        color: white !important;
        width: 100% !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    model = joblib.load('crop_model.pkl')
    le = joblib.load('label_encoder.pkl')
    return model, le

@st.cache_data
def load_data():
    if os.path.exists('crop_dataset.csv'):
        return pd.read_csv('crop_dataset.csv')
    return pd.DataFrame()

def main():
    col_logo, col_title = st.columns([1, 11])
    with col_logo:
        st.markdown("<h1 style='font-size: 3rem; margin:0;'>🌱</h1>", unsafe_allow_html=True)
    with col_title:
        st.title("Intelligent Crop Recommendation System")
    
    st.markdown("<p style='color: #94a3b8; font-size: 1.1rem;'>Leverage advanced machine learning to predict the optimal crop for your specific soil and environmental conditions.</p>", unsafe_allow_html=True)
    
    try:
        model, le = load_models()
    except Exception:
        st.warning("⚠️ Model files not found. Please train the model first by running `train.py`.")
        return

    df = load_data()

    # ------------------ ✅ ADDED EXPECTED COLUMNS ------------------
    expected_cols = ["N", "P", "K", "temperature", "humidity", "pH", "rainfall"]
    # -------------------------------------------------------------

    # Sidebar inputs
    st.sidebar.markdown("### 🎛️ Input Parameters")
    
    input_type = st.sidebar.radio("Prediction Mode", ["Single Prediction", "Batch Prediction (CSV)"])
    st.sidebar.markdown("---")
    
    is_batch = (input_type == "Batch Prediction (CSV)")
    if is_batch:
        st.sidebar.info("💡 To apply a slider value to ALL batch rows, check its override box!")
        
    st.sidebar.markdown("#### Soil Conditions")
    
    ov_N = st.sidebar.checkbox("Override Nitrogen?", value=False) if is_batch else True
    N = st.sidebar.slider("Nitrogen (N) Content", min_value=0, max_value=140, value=50, disabled=(is_batch and not ov_N))
    
    ov_P = st.sidebar.checkbox("Override Phosphorus?", value=False) if is_batch else True
    P = st.sidebar.slider("Phosphorus (P) Content", min_value=5, max_value=145, value=50, disabled=(is_batch and not ov_P))
    
    ov_K = st.sidebar.checkbox("Override Potassium?", value=False) if is_batch else True
    K = st.sidebar.slider("Potassium (K) Content", min_value=5, max_value=205, value=50, disabled=(is_batch and not ov_K))
    
    ov_pH = st.sidebar.checkbox("Override Soil pH?", value=False) if is_batch else True
    pH = st.sidebar.slider("Soil pH", min_value=3.5, max_value=10.0, value=6.5, step=0.1, disabled=(is_batch and not ov_pH))
    
    st.sidebar.markdown("#### Weather Conditions")
    
    ov_temp = st.sidebar.checkbox("Override Temperature?", value=False) if is_batch else True
    temperature = st.sidebar.slider("Temperature (°C)", min_value=8.0, max_value=45.0, value=25.0, step=0.1, disabled=(is_batch and not ov_temp))
    
    ov_hum = st.sidebar.checkbox("Override Humidity?", value=False) if is_batch else True
    humidity = st.sidebar.slider("Humidity (%)", min_value=10.0, max_value=100.0, value=70.0, step=0.1, disabled=(is_batch and not ov_hum))
    
    ov_rain = st.sidebar.checkbox("Override Rainfall?", value=False) if is_batch else True
    rainfall = st.sidebar.slider("Rainfall (mm)", min_value=20.0, max_value=300.0, value=100.0, step=1.0, disabled=(is_batch and not ov_rain))
    
    st.sidebar.markdown("<br>", unsafe_allow_html=True)
    
    if input_type == "Single Prediction":
        input_df = pd.DataFrame([[N, P, K, temperature, humidity, pH, rainfall]],
                                columns=expected_cols)
        
        # ------------------ ✅ FIX APPLIED ------------------
        input_df = fix_input(input_df, expected_cols)
        # --------------------------------------------------

        st.markdown("### 📋 Input Data Context")
        st.dataframe(input_df, use_container_width=True)
        
        pred = model.predict(input_df)
        probs = model.predict_proba(input_df)[0]
        
        predicted_crop = le.inverse_transform(pred)[0]
        confidence = np.max(probs) * 100
        
        st.markdown("### 🏆 Top 1 Prediction (Highest Accuracy)")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="prediction-box">
                <h4 style="margin:0; opacity:0.9;">Recommended Crop</h4>
                <h1 style="margin:5px 0 0 0; font-size:3rem; color: #fff;">{predicted_crop.capitalize()}</h1>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="confidence-box">
                <h4 style="margin:0; opacity:0.9;">Prediction Confidence</h4>
                <h1 style="margin:5px 0 0 0; font-size:3rem; color: #fff;">{confidence:.1f}%</h1>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### 📊 Top 5 Alternative Crops (Based on Inputs)")
        
        top_indices = np.argsort(probs)[::-1][:5]
        top_crops = [str(x).capitalize() for x in le.inverse_transform(top_indices)]
        top_probs = probs[top_indices] * 100
        
        top5_df = pd.DataFrame({
            "Rank": [1, 2, 3, 4, 5],
            "Crop": top_crops,
            "Accuracy (%)": top_probs.round(2)
        })
        st.dataframe(top5_df.set_index("Rank"), use_container_width=True)

    else:
        st.sidebar.markdown("### Upload CSV File")
        uploaded_file = st.sidebar.file_uploader("Must contain: N, P, K, temperature, humidity, pH, rainfall", type="csv")
        
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            st.markdown("### 📋 Uploaded Data Preview")
            st.dataframe(batch_df.head(), use_container_width=True)
            
            required_cols = ["N", "P", "K", "temperature", "humidity", "pH", "rainfall"]
            if all(col in batch_df.columns for col in required_cols):
                if st.button("Run Batch Prediction 🚀"):
                    with st.spinner('Processing batch...'):

                        # ------------------ ✅ FIX APPLIED ------------------
                        batch_fixed = fix_input(batch_df, expected_cols)
                        
                        # Apply User Overrides to both the prediction matrix and the display dataframe
                        if ov_N: batch_fixed['N'] = batch_df['N'] = N
                        if ov_P: batch_fixed['P'] = batch_df['P'] = P
                        if ov_K: batch_fixed['K'] = batch_df['K'] = K
                        if ov_temp: batch_fixed['temperature'] = batch_df['temperature'] = temperature
                        if ov_hum: batch_fixed['humidity'] = batch_df['humidity'] = humidity
                        if ov_pH: batch_fixed['pH'] = batch_df['pH'] = pH
                        if ov_rain: batch_fixed['rainfall'] = batch_df['rainfall'] = rainfall
                        # --------------------------------------------------

                        predictions = model.predict(batch_fixed)
                        probs = model.predict_proba(batch_fixed)
                        max_probs = np.max(probs, axis=1) * 100
                        
                        batch_df['Predicted_Crop'] = [x.capitalize() for x in le.inverse_transform(predictions)]
                        batch_df['Confidence (%)'] = max_probs.round(2)
                        
                        # Sort by highest confidence descending
                        batch_df_sorted = batch_df.sort_values(by='Confidence (%)', ascending=False).reset_index(drop=True)
                        
                        st.success("✨ Batch Prediction Complete!")
                        st.markdown("---")
                        
                        # Top 1 with highest accuracy
                        top1_row = batch_df_sorted.iloc[0]
                        st.markdown("### 🏆 Top 1 Location (Highest Accuracy)")
                        st.markdown("📋 **Input Data Context:**")
                        st.dataframe(pd.DataFrame([top1_row[required_cols]]), use_container_width=True)
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"""
                            <div class="prediction-box">
                                <h4 style="margin:0; opacity:0.9;">Recommended Crop</h4>
                                <h1 style="margin:5px 0 0 0; font-size:3rem; color: #fff;">{top1_row['Predicted_Crop']}</h1>
                            </div>
                            """, unsafe_allow_html=True)
                        with col2:
                            st.markdown(f"""
                            <div class="confidence-box">
                                <h4 style="margin:0; opacity:0.9;">Prediction Confidence</h4>
                                <h1 style="margin:5px 0 0 0; font-size:3rem; color: #fff;">{top1_row['Confidence (%)']:.1f}%</h1>
                            </div>
                            """, unsafe_allow_html=True)
                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        st.markdown("---")
                        st.markdown("### 📊 Top 5 Recommended Locations (By Accuracy)")
                        st.dataframe(batch_df_sorted.head(5), use_container_width=True)
                        
                        csv = batch_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Results (CSV)",
                            data=csv,
                            file_name='crop_predictions_results.csv',
                            mime='text/csv',
                        )
            else:
                missing = [col for col in required_cols if col not in batch_df.columns]
                st.error(f"Missing required columns: {', '.join(missing)}")

    st.markdown("---")
    st.markdown("### 📈 Historical Dataset Insights")
    if not df.empty:
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("#### Crop Distribution")
            crop_counts = df['label'].str.capitalize().value_counts().reset_index()
            crop_counts.columns = ['Crop', 'Samples']
            fig1 = px.bar(crop_counts, x='Crop', y='Samples', 
                          color='Samples', color_continuous_scale='Teal')
            fig1.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f8fafc',
                xaxis_tickangle=-45,
                margin=dict(t=20)
            )
            st.plotly_chart(fig1, use_container_width=True)
            
        with col_chart2:
            st.markdown("#### Rainfall Requirements")
            rain_dist = df.groupby('label')['rainfall'].mean().reset_index()
            rain_dist['label'] = rain_dist['label'].str.capitalize()
            rain_dist = rain_dist.sort_values(by='rainfall')
            
            fig2 = px.line(rain_dist, x='label', y='rainfall', markers=True)
            fig2.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#f8fafc'
            )
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No historical data found.")

if __name__ == "__main__":
    main()