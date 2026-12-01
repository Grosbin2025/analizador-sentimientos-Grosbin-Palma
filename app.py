import streamlit as st
import joblib
import re


st.set_page_config(page_title="Analizador de Sentimientos", page_icon="🧠", layout="wide")


st.markdown("""
    <style>
    /* Fondo principal */
    .stApp {
        background-color: #f4f6f9;
    }
    
    /* Estilo del botón principal */
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 12px;
        padding: 12px 24px;
        font-weight: bold;
        font-size: 16px;
        border: none;
        transition: 0.3s;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: scale(1.02);
    }
    
    /* Estilo del cuadro de texto */
    .stTextArea textarea {
        border-radius: 10px;
        border: 2px solid #d1d5db;
        font-size: 16px;
    }
    
    /* Estilo de la barra lateral */
    [data-testid="stSidebar"] {
        background-color: #1f2937;
        color: white;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] p, [data-testid="stSidebar"] h3 {
        color: white;
    }
    
    /* Tarjeta de resultado */
    .result-card {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load('modelo_sentimientos.joblib')

model = load_model()

def clean_text(text):
    text = text.lower() 
    text = re.sub(r'<.*?>', '', text) 
    text = re.sub(r'[^a-z\s]', '', text) 
    text = re.sub(r'\s+', ' ', text).strip() 
    return text


with st.sidebar:
    st.title("🧠 Sobre el Proyecto")
    st.write("**Estudiante:** Grosbin Jafeth Palma")
    st.write("**Asignatura:** Computación en la Nube")
    st.divider()
    st.write("**Tecnologías usadas:**")
    st.write("- Scikit-Learn (Machine Learning)")
    st.write("- Regresión Logística + TF-IDF")
    st.write("- Streamlit Cloud")
    st.write("- GitHub")
    st.divider()
    


st.title("Analizador de Sentimientos de Reseñas")
st.write("Descubre si una reseña es Positiva, Negativa o Neutral usando Inteligencia Artificial.")


review_text = st.text_area("Escribe tu reseña :")


if st.button("Analizar Sentimiento"):
    if review_text.strip() != "":
        with st.spinner("Analizando texto..."):
            
            cleaned_text = clean_text(review_text)
            prediction = model.predict([cleaned_text])[0]
            probabilities = model.predict_proba([cleaned_text])[0]
            confidence = probabilities.max() * 100
        
        st.divider()
        st.subheader("Resultados del Análisis:")
        
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == "Positivo":
                st.success(f"### Sentimiento: {prediction} 🟢")
            elif prediction == "Negativo":
                st.error(f"### Sentimiento: {prediction} 🔴")
            else:
                st.warning(f"### Sentimiento: {prediction} 🟡")
                
        with col2:
            st.write("**Nivel de Confianza:**")
            st.progress(int(confidence))
            st.write(f"{confidence:.2f}%")
            
      
