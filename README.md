## analizador-sentimientos-Grosbin-Palma

* **Estudiante:** Grosbin Jafeth Gutierrez Palma
* **Descripción:** Servicio web desarrollado con NLP y Machine Learning (Regresión Logística + TF-IDF) capaz de clasificar reseñas de Amazon en Positivo, Negativo o Neutral

## Enlaces
* **Dataset de Kaggle:**https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
* **Notebook de Google Colab:**https://colab.research.google.com/drive/1ry92gLFqQZ2ap3mLno8ya4klg3iltN1V?usp=sharing
* **Aplicación en Streamlit:**

## Evidencias de Pruebas
### 1. Métricas en Google Colab 
<img width="1788" height="717" alt="image" src="https://github.com/user-attachments/assets/8fd0dea8-c9a2-48b6-a036-535507ecfa41" />
El modelo obtuvo una exactitud del **69.67%** al clasificar comentarios en tres categorías: Negativo, Neutral y Positivo.
Según los resultados, tuvo un mejor desempeño identificando comentarios positivos, con un F1-score de 0.78.
Finalmente, el modelo fue exportado correctamente en formato `modelo_sentimientos.joblib` para utilizarlo posteriormente en la aplicación de Streamlit.

### 2. Clasificador en Streamlit
