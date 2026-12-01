import streamlit as st
import joblib
import re


st.set_page_config(page_title="Analizador de Sentimientos", page_icon="🧠", layout="wide")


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
            
      
