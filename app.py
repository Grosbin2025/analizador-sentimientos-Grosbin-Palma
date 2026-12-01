import streamlit as st
import joblib
import requests
import urllib.parse
import re

st.set_page_config(page_title="Analizador de Sentimientos", page_icon="📝")

@st.cache_resource
def load_model():
    return joblib.load('modelo_sentimientos.joblib')

model = load_model()


def traducir_texto(texto):
    try:
        url = "https://api.mymemory.translated.net/get?q=" + urllib.parse.quote(texto) + "&langpair=es|en"
        respuesta = requests.get(url)
        datos = respuesta.json()
        return datos['responseData']['translatedText']
    except Exception as e:
        return texto 


def clean_text(text):
    text = text.lower() 
    text = re.sub(r'<.*?>', '', text) 
    text = re.sub(r'[^a-z\s]', '', text) 
    text = re.sub(r'\s+', ' ', text).strip() 
    return text

st.title("Computación en la Nube - Analizador de Sentimientos")
st.write("Estudiante: **Grosbin Jafeth Palma**")
st.write("Escribe una reseña y presiona el botón para saber si es Positiva, Negativa o Neutral.")

review_text = st.text_area("Escribe tu reseña aquí:", height=150)

if st.button("Analizar Sentimiento"):
    if review_text.strip() != "":
        try:
            with st.spinner("Traduciendo y analizando..."):
                
             
                translated_text = traducir_texto(review_text)
                
                cleaned_translated_text = clean_text(translated_text)
                
                prediction = model.predict([cleaned_translated_text])[0]
                probabilities = model.predict_proba([cleaned_translated_text])[0]
                confidence = probabilities.max() * 100
            
            st.subheader("Resultado:")
            
            if prediction == "Positivo":
                st.success(f"**Sentimiento:** {prediction} 🟢")
            elif prediction == "Negativo":
                st.error(f"**Sentimiento:** {prediction} 🔴")
            else:
                st.warning(f"**Sentimiento:** {prediction} 🟡")
                
            st.write(f"**Confianza del modelo:** {confidence:.2f}%")
           
            with st.expander("Ver traducción al inglés usada por el modelo"):
                st.info(f"Texto traducido: {translated_text}")
                st.info(f"Texto limpio (el que lee la IA): {cleaned_translated_text}")
                
        except Exception as e:
            st.error(f"Ocurrió un error al procesar el texto: {e}")
    else:
        st.info("Por favor, ingresa un texto para analizar.")
