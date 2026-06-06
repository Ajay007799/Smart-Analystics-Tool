import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

st.set_page_config(page_title="Smart Analytics Tool", layout="wide")

def load_demo():
    return pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")

def main():
    st.title("Smart Analytics Tool")
    st.caption("Upload any CSV and instantly inspect structure, missingness, summary statistics, and visual patterns.")

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    use_demo = st.toggle("Load demo Titanic dataset instead", value=True)

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        source = "Uploaded CSV"
    elif use_demo:
        df = load_demo()
        source = "Demo Titanic dataset"
    else:
        st.info("Upload a CSV file or enable the demo dataset.")
        return

    st.success(f"Loaded: {source} — {df.shape[0]} rows × {df.shape[1]} columns")

    c1, c2 = st.columns([1.2, 0.8])
    with c1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)
    with c2:
        st.subheader("Column Types")
        dtype_df = pd.DataFrame({"Column": df.columns, "Dtype": [str(t) for t in df.dtypes.values]})
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    st.subheader("Missing Value Analysis")
    missing = df.isna().sum().sort_values(ascending=False)
    miss_df = pd.DataFrame({"Column": missing.index, "Missing": missing.values, "Missing %": (missing.values / len(df) * 100).round(2)})
    left, right = st.columns([0.95, 1.05])
    with left:
        st.dataframe(miss_df, use_container_width=True, hide_index=True)
    with right:
        fig = px.bar(miss_df[miss_df["Missing"] > 0], x="Column", y="Missing", title="Missing Values by Column")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Basic Statistical Summary")
    num_df = df.select_dtypes(include=np.number)
    if not num_df.empty:
        st.dataframe(num_df.describe().T, use_container_width=True)
    else:
        st.info("No numeric columns available for statistical summary.")

    st.subheader("Dynamic Visualizations")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    v1, v2, v3 = st.columns(3)
    with v1:
        chart1 = st.selectbox("Chart 1", ["Histogram", "Box Plot", "Bar Count"])
    with v2:
        chart2 = st.selectbox("Chart 2", ["Scatter Plot", "Line Plot", "Violin Plot"])
    with v3:
        chart3 = st.selectbox("Chart 3", ["Correlation Heatmap", "Pie Chart", "Count Plot"])

    c1, c2 = st.columns(2)
    with c1:
        if chart1 == "Histogram" and numeric_cols:
            x = st.selectbox("Histogram column", numeric_cols, key="h_x")
            st.plotly_chart(px.histogram(df, x=x, nbins=30, title=f"Histogram of {x}"), use_container_width=True)
        elif chart1 == "Box Plot" and numeric_cols:
            y = st.selectbox("Box plot column", numeric_cols, key="b_x")
            st.plotly_chart(px.box(df, y=y, title=f"Box Plot of {y}"), use_container_width=True)
        elif chart1 == "Bar Count" and categorical_cols:
            x = st.selectbox("Category column", categorical_cols, key="c_x")
            counts = df[x].astype(str).value_counts().reset_index()
            counts.columns = [x, "Count"]
            st.plotly_chart(px.bar(counts.head(20), x=x, y="Count", title=f"Top Categories in {x}"), use_container_width=True)
        else:
            st.info("Not enough suitable columns for Chart 1.")

    with c2:
        if chart2 == "Scatter Plot" and len(numeric_cols) >= 2:
            x = st.selectbox("X axis", numeric_cols, key="s_x")
            y = st.selectbox("Y axis", [c for c in numeric_cols if c != x], key="s_y")
            color = st.selectbox("Color by", ["None"] + categorical_cols, key="s_c")
            fig = px.scatter(df, x=x, y=y, color=None if color == "None" else color, title=f"{y} vs {x}")
            st.plotly_chart(fig, use_container_width=True)
        elif chart2 == "Line Plot" and len(numeric_cols) >= 1:
            y = st.selectbox("Line column", numeric_cols, key="l_y")
            st.plotly_chart(px.line(df.reset_index(), x="index", y=y, title=f"Trend of {y}"), use_container_width=True)
        elif chart2 == "Violin Plot" and numeric_cols:
            y = st.selectbox("Violin column", numeric_cols, key="v_y")
            st.plotly_chart(px.violin(df, y=y, box=True, points="all", title=f"Violin Plot of {y}"), use_container_width=True)
        else:
            st.info("Not enough suitable columns for Chart 2.")

    if chart3 == "Correlation Heatmap" and len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True)
        st.plotly_chart(px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Heatmap"), use_container_width=True)
    elif chart3 == "Pie Chart" and categorical_cols:
        cat = st.selectbox("Pie category", categorical_cols, key="p_cat")
        counts = df[cat].astype(str).value_counts().reset_index().head(10)
        counts.columns = [cat, "Count"]
        st.plotly_chart(px.pie(counts, names=cat, values="Count", title=f"Pie Chart of {cat}"), use_container_width=True)
    elif chart3 == "Count Plot" and categorical_cols:
        cat = st.selectbox("Count category", categorical_cols, key="cp_cat")
        counts = df[cat].astype(str).value_counts().reset_index().head(15)
        counts.columns = [cat, "Count"]
        st.plotly_chart(px.bar(counts, x=cat, y="Count", title=f"Count Plot of {cat}"), use_container_width=True)
    else:
        st.info("Not enough suitable columns for Chart 3.")

    st.subheader("Data Quality Notes")
    st.write(f"Duplicate rows: {df.duplicated().sum()}")
    st.write(f"Total missing cells: {int(df.isna().sum().sum())}")

if __name__ == "__main__":
    main()
