import streamlit as st
import joblib
import re

st.set_page_config(page_title="Analizador de Sentimientos", page_icon="📝")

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

st.title("Computación en la Nube - Analizador de Sentimiento-Estudiante: **Grosbin Jafeth Palmas")
st.write("Escribe una reseña de Amazon (en inglés) y presiona el botón para saber si es Positiva, Negativa o Neutral.")


review_text = st.text_area("Escribe tu reseña aquí:", height=150)

if st.button("Analizar Sentimiento"):
    if review_text.strip() != "":
        with st.spinner("Analizando..."):
            
          
            cleaned_text = clean_text(review_text)
            prediction = model.predict([cleaned_text])[0]
            probabilities = model.predict_proba([cleaned_text])[0]
            confidence = probabilities.max() * 100
        
        st.subheader("Resultado:")
        
        if prediction == "Positivo":
            st.success(f"**Sentimiento:** {prediction} 🟢")
        elif prediction == "Negativo":
            st.error(f"**Sentimiento:** {prediction} 🔴")
        else:
            st.warning(f"**Sentimiento:** {prediction} 🟡")
            
        st.write(f"**Confianza del modelo:** {confidence:.2f}%")
        
        
        with st.expander("Ver detalles técnicos"):
            st.info(f"Texto procesado por el modelo: {cleaned_text}")
    else:
        st.info("Por favor, ingresa un texto para analizar.")
