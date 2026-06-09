import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

st.set_page_config(page_title="CSV Analytics Dashboard", layout="wide")

st.title("CSV Analytics Dashboard")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    df = df.loc[:, ~df.columns.str.contains("^unnamed", case=False)]

    st.success("Dataset loaded successfully!")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Shape")
    st.write(df.shape)

    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    for column in df.columns:
        if df[column].isnull().sum() > 0:
            if df[column].dtype == "object":
                df[column].fillna(df[column].mode()[0], inplace=True)
            else:
                df[column].fillna(df[column].median(), inplace=True)

    df.drop_duplicates(inplace=True)

    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = df.select_dtypes(include=["object", "category"]).columns.tolist()

    categorical_columns = [
        col for col in categorical_columns
        if df[col].nunique() < 20
    ]

    st.subheader("Numeric Columns")
    st.write(numeric_columns)

    st.subheader("Categorical Columns")
    st.write(categorical_columns)

    st.subheader("Correlation Heatmap")
    if len(numeric_columns) >= 2:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(df[numeric_columns].corr(), annot=True, ax=ax)
        st.pyplot(fig)

    st.subheader("Categorical Bar Charts")
    for col in categorical_columns[:3]:
        count_data = df[col].value_counts().head(10).reset_index()
        count_data.columns = [col, "count"]

        fig = px.bar(
            count_data,
            x=col,
            y="count",
            color=col,
            title=f"Interactive Bar Chart of {col}",
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Numeric Histograms")
    for col in numeric_columns[:3]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df[col], bins=20, color="skyblue", edgecolor="black")
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

    st.subheader("Scatter Plot")
    if len(numeric_columns) >= 2:
        color_col = categorical_columns[0] if len(categorical_columns) > 0 else None

        fig = px.scatter(
            df,
            x=numeric_columns[0],
            y=numeric_columns[1],
            color=color_col,
            title=f"{numeric_columns[0]} vs {numeric_columns[1]}",
            color_discrete_sequence=px.colors.qualitative.Bold
        )

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Cleaned Dataset",
        csv,
        "cleaned_dataset.csv",
        "text/csv"
    )
else:
    st.info("Please upload a CSV file to start analysis.")