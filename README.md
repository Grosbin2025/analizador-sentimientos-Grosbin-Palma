## Analizador-sentimientos-Grosbin-Palma

* **Estudiante:** Grosbin Jafeth Gutierrez Palma
* **Descripción:** Servicio web desarrollado con NLP y Machine Learning (Regresión Logística + TF-IDF) capaz de clasificar reseñas de Amazon en Positivo, Negativo o Neutral

## Enlaces
* **Dataset de Kaggle:**https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
* **Notebook de Google Colab:**https://colab.research.google.com/drive/1ry92gLFqQZ2ap3mLno8ya4klg3iltN1V?usp=sharing
* **Aplicación en Streamlit:**https://grosbinpalmaclass3.streamlit.app/ postd:las reseñas acá son en ingles que se introducen ing. abajo le explico el porque 

## Evidencias de Pruebas
### 1. Métricas en Google Colab 
<img width="1788" height="717" alt="image" src="https://github.com/user-attachments/assets/8fd0dea8-c9a2-48b6-a036-535507ecfa41" />
El modelo obtuvo una exactitud del 69.67% al clasificar comentarios en tres categorías: Negativo, Neutral y Positivo.
Según los resultados, tuvo un mejor desempeño identificando comentarios positivos, con un F1-score de 0.78.
Finalmente, el modelo fue exportado correctamente en formato `modelo_sentimientos.joblib` para utilizarlo posteriormente en la aplicación de Streamlit.

### 2. Clasificador en Streamlit
<img width="1917" height="927" alt="image" src="https://github.com/user-attachments/assets/f2f8482c-c7ae-4948-848f-53ce93498874" />
<img width="1918" height="927" alt="image" src="https://github.com/user-attachments/assets/d53da187-b5a8-4002-8d44-8746e7bf922a" />
<img width="1918" height="926" alt="image" src="https://github.com/user-attachments/assets/56bd68d9-3f74-4f0a-94e2-d65201b58c80" />


Ingeniera, el modelo de clasificación fue entrenado con el dataset de Amazon Fine Food Reviews, el cual está íntegramente en inglés,el algoritmo de NLP (TF-IDF + Regresión Logística) construye un vocabulario basado en las palabras con las que se entrena,por lo tanto, para que el modelo calcule probabilidades reales y no se confunda, la entrada de texto debe estar en el mismo idioma del entrenamiento osea inglés,si quisiera hacerlo en español, tendría que buscar un dataset en español pero como la guía sugería el dataset de Amazon, lo dejé en su idioma original, espero no haya ningún problema de haber dejado así 



