import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import pickle
from sklearn.linear_model import LinearRegression
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "trained_model.pkl"

# Загрузка модели
@st.cache_resource
def load_model():
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    return model
try:
    OBJECTS = load_model()
    MODEL = OBJECTS['model']
    SCALER = OBJECTS['scaler']
    NUMERIC_COLS = OBJECTS['numeric_cols']
except Exception as e:
    st.error(f"Ошибка загрузки модели: {e}")
    st.stop()
    
uploaded_file = st.file_uploader("Загрузите CSV файл", type = ["csv"])

if uploaded_file is None:
    st.warning("Файл не загружен. Загрузите CSV файл")
else:
    df = pd.read_csv(uploaded_file)
    st.dataframe(df)
    
    if st.checkbox("Показать статистики по числовым столбцам"):
        st.dataframe(df.describe())
    
    if st.checkbox("Показать статистики по категориальным столбцам"):
        st.dataframe(df.describe(include = 'object'))
        
    st.header("Визуализации")
    
    st.subheader("Корреляции признаков")
    correlation_matrix = df.corr(numeric_only = True)
    heatmap = sns.heatmap(correlation_matrix)
    st.pyplot(heatmap.get_figure())
    plt.clf()
    
    st.subheader("Попарное распределение признаков")
    plot = sns.pairplot(df)
    st.pyplot(plot)
    
    # Делаем предсказания
    X_pred = df[NUMERIC_COLS].values
    scaled_X_pred = SCALER.transform(X_pred)
    y_pred = MODEL.predict(scaled_X_pred)
    df['predicted_selling_price'] = y_pred
    st.subheader("Предсказанние цены")
    st.write(df)

    

 