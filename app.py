import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import io

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Churn Intel Pro | Enterprise", layout="wide")

# ---------- HIGH-END UI STYLING ----------
st.markdown("""
<style>
    .stApp { background-color: #F0F2F6; }
    .main-header { font-size: 36px; font-weight: 800; color: #1E3A8A; letter-spacing: -1px; }
    .card { 
        background: white; 
        padding: 25px; 
        border-radius: 15px; 
        box-shadow: 0 10px 25px rgba(0,0,0,0.05); 
        margin-bottom: 20px;
    }
    .stMetric {
        background: white;
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.03);
    }
    .instruction-box {
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
        color: white;
        padding: 25px;
        border-radius: 15px;
        margin-bottom: 30px;
    }
</style>
""", unsafe_allow_html=True)

# ---------- ASSET LOADING ----------
@st.cache_resource
def load_resources():
    try:
        model = pickle.load(open("churn_model.pkl", "rb"))
        cols = pickle.load(open("model_columns.pkl", "rb"))
        return model, cols
    except:
        return None, None

model, model_columns = load_resources()

# ---------- SIDEBAR ----------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/893/893257.png", width=80)
    st.markdown("### **Command Center**")
    uploaded_file = st.file_uploader("Upload Business Data", type=["csv"])
    st.write("---")
    st.caption("v2.1 Build | Enterprise Edition")

# ---------- DYNAMIC TEMPLATE GENERATOR ----------
def get_csv_template():
    # Use standard names from the Telco dataset
    cols = ['customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents', 
            'tenure', 'PhoneService', 'MultipleLines', 'InternetService', 
            'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 
            'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 
            'PaymentMethod', 'MonthlyCharges', 'TotalCharges']
    df_temp = pd.DataFrame(columns=cols)
    # Sample data for guidance
    df_temp.loc[0] = ['0000-TEST', 'Female', 0, 'No', 'No', 1, 'Yes', 'No', 'Fiber optic', 'No', 'No', 'No', 'No', 'No', 'No', 'Month-to-month', 'Yes', 'Electronic check', 75.0, 75.0]
    return df_temp.to_csv(index=False).encode('utf-8')

# ---------- WELCOME SCREEN ----------
if not uploaded_file:
    st.markdown('<p class="main-header">🚀 Churn Intelligence Pro</p>', unsafe_allow_html=True)
    
    col_left, col_right = st.columns([2,1])
    with col_left:
        st.markdown("""
        <div class="instruction-box">
            <h2 style='margin-top:0;'>Welcome, Analyst.</h2>
            <p>This enterprise tool uses machine learning to predict customer churn risk. To ensure the model works accurately, follow the steps below:</p>
            <ol>
                <li><b>Download</b> the CSV template to see the required column names.</li>
                <li><b>Format</b> your data (Ensure 'tenure' and 'MonthlyCharges' are numerical).</li>
                <li><b>Upload</b> to unlock deep-dive visuals and priority contact lists.</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
        st.download_button("📥 Download Required CSV Template", get_csv_template(), "churn_template.csv", "text/csv")
    
    with col_right:
        st.image("https://img.freepik.com/free-vector/predictive-analytics-concept-illustration_114360-3235.jpg")

# ---------- MAIN APP LOGIC ----------
else:
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.str.strip()

    # PREDICTION ENGINE
    def run_analysis(input_df, model_cols):
        temp = input_df.copy()
        if 'TotalCharges' in temp.columns:
            temp['TotalCharges'] = pd.to_numeric(temp['TotalCharges'], errors='coerce').fillna(0)
        processed = pd.get_dummies(temp)
        final_features = processed.reindex(columns=model_cols, fill_value=0)
        return model.predict(final_features), model.predict_proba(final_features)[:, 1]

    preds, probs = run_analysis(df, model_columns)
    df['Churn_Prob'] = (probs * 100).round(2)
    df['Status'] = ["Churn" if p == 1 else "Retain" for p in preds]

    # --- KPI METRICS ---
    st.markdown('<p class="main-header">📊 Visual Intelligence Dashboard</p>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", len(df))
    k2.metric("High Risk Accounts", sum(preds), delta=f"{(sum(preds)/len(df))*100:.1f}%", delta_color="inverse")
    k3.metric("Avg Risk Score", f"{df['Churn_Prob'].mean():.1f}%")
    k4.metric("Revenue at Risk", f"${df[df['Status']=='Churn']['MonthlyCharges'].sum():,.0f}")

    # --- TABS ---
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Strategic Filters", "📈 Advanced Analytics", "📋 Contact List", "📖 Documentation"])

    with tab1:
        st.write("### Demographic Drill-down")
        # Advanced Filtering: Auto-detects columns from the user's file
        available_filters = [c for c in ['SeniorCitizen', 'gender', 'Contract', 'InternetService', 'Dependents'] if c in df.columns]
        
        c_filter, c_val = st.columns(2)
        with c_filter:
            sel_col = st.selectbox("Select Category to Filter:", available_filters)
        with c_val:
            sel_val = st.selectbox("Select Value:", df[sel_col].unique())
        
        filtered_df = df[df[sel_col] == sel_val]
        st.success(f"Displaying {len(filtered_df)} records for {sel_col}: {sel_val}")
        st.dataframe(filtered_df, use_container_width=True)

    with tab2:
        st.markdown("### 📈 Deep-Dive Visual Analytics")
        
        r1_c1, r1_c2 = st.columns(2)
        with r1_c1:
            st.write("#### 🥧 Overall Churn Composition")
            fig1, ax1 = plt.subplots(figsize=(6, 6))
            df['Status'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], ax=ax1, explode=(0, 0.1), shadow=True)
            st.pyplot(fig1)
        
        with r1_c2:
            st.write("#### 📜 Risk by Contract Type")
            if 'Contract' in df.columns:
                fig2, ax2 = plt.subplots()
                sns.countplot(x='Contract', hue='Status', data=df, palette='viridis', ax=ax2)
                st.pyplot(fig2)

        st.divider()

        r2_c1, r2_c2 = st.columns(2)
        with r2_c1:
            st.write("#### 📉 Monthly Charges vs. Risk Score")
            fig3, ax3 = plt.subplots()
            sns.scatterplot(data=df, x='MonthlyCharges', y='Churn_Prob', hue='Status', palette='magma', alpha=0.6, ax=ax3)
            st.pyplot(fig3)
        
        with r2_c2:
            st.write("#### ⏳ Tenure vs. Churn Status")
            fig4, ax4 = plt.subplots()
            sns.boxplot(x='Status', y='tenure', data=df, palette='Set2', ax=ax4)
            st.pyplot(fig4)

        st.divider()
        st.write("#### 🔑 Model Feature Importance (Why they churn)")
        if hasattr(model, 'feature_importances_'):
            imp = pd.Series(model.feature_importances_, index=model_columns).sort_values(ascending=False).head(10)
            st.bar_chart(imp)

    with tab3:
        st.write("### High Priority Contact List")
        priority = df.sort_values(by='Churn_Prob', ascending=False).head(50)
        st.dataframe(priority[['customerID', 'Status', 'Churn_Prob', 'MonthlyCharges', 'tenure']], use_container_width=True)
        
        csv_out = df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Export Full Prediction Report", csv_out, "churn_analysis_final.csv", "text/csv")

    with tab4:
        st.markdown("### 📖 Data Dictionary & System Requirements")
        st.info("To avoid errors, ensure your CSV matches the expected column definitions below.")
        
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("""
            **Core Features:**
            - `tenure`: Number of months with the company.
            - `MonthlyCharges`: Current monthly bill.
            - `TotalCharges`: Cumulative charges.
            - `Contract`: Month-to-month, One year, Two year.
            """)
        with d2:
            st.markdown("""
            **Demographics:**
            - `SeniorCitizen`: 1 for Yes, 0 for No.
            - `gender`: Male / Female.
            - `Dependents / Partner`: Yes / No.
            - `InternetService`: Fiber optic, DSL, No.
            """)
        st.warning("👉 **Pro Tip:** If your data has a column like 'Employee Joining Date', you must convert it to an integer representing 'Months Active' and name the column **tenure**.")