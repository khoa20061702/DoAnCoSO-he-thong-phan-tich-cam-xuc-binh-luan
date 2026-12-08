"""Ứng dụng web Streamlit. Chạy: streamlit run app.py"""
import pandas as pd
import plotly.express as px
import streamlit as st

from src.predict import predict_df, predict_one

LABEL_VI = {"positive": "Tích cực", "negative": "Tiêu cực", "neutral": "Trung lập"}

st.set_page_config(page_title="Phân tích cảm xúc bình luận", layout="wide")
st.title("Hệ thống phân tích cảm xúc bình luận tiếng Việt")

tab1, tab2 = st.tabs(["Phân tích một bình luận", "Phân tích file CSV + Dashboard"])

with tab1:
    text = st.text_area("Nhập bình luận", height=120)
    if st.button("Phân tích") and text.strip():
        try:
            label = predict_one(text)
            st.success(f"Kết quả: **{LABEL_VI.get(label, label)}**")
        except FileNotFoundError as e:
            st.error(str(e))

with tab2:
    file = st.file_uploader("Tải file CSV (cột `text`, tùy chọn `date`)", type="csv")
    if file:
        df = pd.read_csv(file)
        if "text" not in df.columns:
            st.error("File cần có cột `text`.")
        else:
            try:
                res = predict_df(df)
            except FileNotFoundError as e:
                st.error(str(e))
                st.stop()
            res["Cảm xúc"] = res["sentiment"].map(LABEL_VI)
            c1, c2 = st.columns(2)
            counts = res["Cảm xúc"].value_counts().reset_index()
            counts.columns = ["Cảm xúc", "Số lượng"]
            c1.plotly_chart(px.pie(counts, names="Cảm xúc", values="Số lượng",
                                   title="Tỷ lệ cảm xúc"), use_container_width=True)
            if "date" in res.columns:
                res["date"] = pd.to_datetime(res["date"], errors="coerce")
                trend = res.dropna(subset=["date"]).groupby(
                    [res["date"].dt.date, "Cảm xúc"]).size().reset_index(name="Số lượng")
                c2.plotly_chart(px.line(trend, x="date", y="Số lượng", color="Cảm xúc",
                                        title="Xu hướng theo thời gian"), use_container_width=True)
            st.dataframe(res)
            st.download_button("Tải kết quả CSV", res.to_csv(index=False).encode("utf-8-sig"),
                               "ket_qua_phan_tich.csv", "text/csv")
