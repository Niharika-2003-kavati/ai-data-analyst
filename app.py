import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from utils.eda import (get_eda_summary, get_data_quality_score,
                       get_missing_summary, get_column_types)
from utils.charts import (bar_chart, histogram_chart, box_plot,
                          correlation_heatmap, pie_chart)
from utils.ai_analyst import ask_ai, get_auto_insights

load_dotenv()

# --- Page Config ---
st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
    <style>
    .main { padding: 2rem; }
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #667eea;
    }
    .stAlert { border-radius: 10px; }
    h1 { color: #667eea; }
    h2 { color: #764ba2; }
    .sidebar .sidebar-content { background-color: #f0f2f6; }
    </style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png",
             width=80)
    st.title("AI Data Analyst")
    st.markdown("---")

    st.markdown("### 👩‍💻 Built By")
    st.markdown("**Niharika**")
    st.markdown("Data Science Enthusiast")
    st.markdown("---")

    st.markdown("### 🛠️ Tech Stack")
    st.markdown("""
    - 🐍 Python
    - 📊 Pandas & Plotly
    - 🤖 Groq LLM
    - 🌐 Streamlit
    """)
    st.markdown("---")

    st.markdown("### 📌 Features")
    st.markdown("""
    - ✅ Auto EDA
    - ✅ Smart Charts
    - ✅ AI Insights
    - ✅ Ask AI Anything
    """)
    st.markdown("---")

    st.markdown("### 📂 Supported Files")
    st.markdown("CSV files only")
    st.markdown("---")
    st.markdown("Made with ❤️ using Streamlit")

# --- Main Area ---
st.title("🤖 AI Data Analyst Dashboard")
st.markdown("##### Upload any CSV file and get instant AI-powered insights!")
st.markdown("---")

# --- File Upload ---
uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # File Info Banner
    col_a, col_b, col_c = st.columns(3)
    col_a.success(f"✅ File: **{uploaded_file.name}**")
    col_b.info(f"📦 Size: **{round(uploaded_file.size/1024, 2)} KB**")
    col_c.info(f"📐 Shape: **{df.shape[0]} rows × {df.shape[1]} columns**")

    st.markdown("---")

    # --- Section 1: Dataset Overview ---
    st.subheader("📋 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Duplicate Rows", get_eda_summary(df)["duplicate_rows"])
    col4.metric("Data Quality Score", f"{get_data_quality_score(df)}%")

    st.markdown("---")

    # --- Section 2: Column Types ---
    st.subheader("🔍 Column Types")
    col_types = get_column_types(df)
    c1, c2, c3 = st.columns(3)
    c1.info(f"🔢 Numeric Columns: {len(col_types['numeric'])}\n\n" +
            "\n".join(col_types['numeric']))
    c2.info(f"🔤 Categorical Columns: {len(col_types['categorical'])}\n\n" +
            "\n".join(col_types['categorical']))
    c3.info(f"📅 Datetime Columns: {len(col_types['datetime'])}\n\n" +
            (", ".join(col_types['datetime']) if col_types['datetime'] else "None"))

    st.markdown("---")

    # --- Section 3: Sample Data ---
    st.subheader("👀 Sample Data (First 5 Rows)")
    st.dataframe(df.head(), use_container_width=True)

    st.markdown("---")

    # --- Section 4: Statistical Summary ---
    st.subheader("📊 Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

    st.markdown("---")

    # --- Section 5: Missing Values ---
    st.subheader("⚠️ Missing Values")
    missing = get_missing_summary(df)
    if missing is None:
        st.success("✅ No missing values found in this dataset!")
    else:
        st.warning(f"Found missing values in {len(missing)} columns:")
        st.dataframe(missing, use_container_width=True)

    st.markdown("---")

    # --- Section 6: Smart Charts ---
    st.subheader("📈 Smart Charts")

    if col_types['categorical']:
        st.markdown("### 🔤 Categorical Column Charts")
        selected_cat = st.selectbox("Select Categorical Column",
                                    col_types['categorical'])
        chart_type = st.radio("Chart Type", ["Bar Chart", "Pie Chart"],
                              horizontal=True)
        if chart_type == "Bar Chart":
            st.plotly_chart(bar_chart(df, selected_cat),
                           use_container_width=True)
        else:
            st.plotly_chart(pie_chart(df, selected_cat),
                           use_container_width=True)

    if col_types['numeric']:
        st.markdown("### 🔢 Numeric Column Charts")
        selected_num = st.selectbox("Select Numeric Column",
                                    col_types['numeric'])
        num_chart_type = st.radio("Chart Type", ["Histogram", "Box Plot"],
                                  horizontal=True)
        if num_chart_type == "Histogram":
            st.plotly_chart(histogram_chart(df, selected_num),
                           use_container_width=True)
        else:
            st.plotly_chart(box_plot(df, selected_num),
                           use_container_width=True)

    st.markdown("### 🔥 Correlation Heatmap")
    heatmap = correlation_heatmap(df)
    if heatmap is None:
        st.info("Need at least 2 numeric columns for correlation heatmap.")
    else:
        st.plotly_chart(heatmap, use_container_width=True)

    st.markdown("---")

    # --- Section 7: Auto AI Insights ---
    st.subheader("🧠 Auto AI Insights")
    st.markdown("Click the button to generate AI powered insights!")
    if st.button("✨ Generate AI Insights", type="primary"):
        with st.spinner("🤖 AI is analyzing your data..."):
            insights = get_auto_insights(df)
        st.success("Here are your AI insights:")
        st.markdown(insights)

    st.markdown("---")

    # --- Section 8: Ask AI Anything ---
    st.subheader("💬 Ask AI About Your Data")
    st.markdown("Ask anything about your dataset in plain English!")

    user_question = st.text_input("💭 Type your question here...",
                                   placeholder="e.g. Which column has most missing values?")
    if user_question:
        with st.spinner("🤖 AI is thinking..."):
            answer = ask_ai(df, user_question)
        st.markdown("### 🤖 AI Answer:")
        st.info(answer)

    st.markdown("---")
    st.markdown("##### 🤖 AI Data Analyst Dashboard | Built with Streamlit & Groq")

else:
    # Welcome Screen
    st.markdown("""
    ## 👋 Welcome to AI Data Analyst Dashboard!

    ### How to use:
    1. 📂 **Upload** any CSV file using the button above
    2. 📋 **View** automatic dataset overview and statistics
    3. 📈 **Explore** interactive charts and visualizations
    4. 🧠 **Generate** AI insights with one click
    5. 💬 **Ask** any question about your data in plain English

    ### What this app can do:
    - ✅ Auto EDA — rows, columns, data types, duplicates
    - ✅ Data quality scoring
    - ✅ Smart charts — bar, pie, histogram, box plot, heatmap
    - ✅ AI powered insights using Groq LLM
    - ✅ Natural language Q&A about your data
    """)

    st.info("👆 Upload a CSV file from the button above to get started!")