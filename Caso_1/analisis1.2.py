import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Cargar los datos
df = pd.read_csv('vinotinto.csv')

# Nombres de las columnas basados en la descripción
column_names = [
    'Acidez_Fija', 'Acidez_Volatil', 'Acido_Citrico', 'Azucar_Residual', 
    'Cloruros', 'Dioxido_Azufre_Libre', 'Dioxido_Azufre_Total', 'Densidad', 
    'pH', 'Sulfatos', 'Alcohol', 'Calidad'
]

df.columns = column_names

# Filtrar vinos con calidad ≥ 8
vinos_alta_calidad = df[df['Calidad'] >= 7]

# Calcular promedios de las características para vinos de alta calidad
promedios_alta_calidad = vinos_alta_calidad.mean()

print("Valores promedio para vinos con calidad ≥ 7:")
print(promedios_alta_calidad)

# Visualización comparativa
fig, axes = plt.subplots(3, 4, figsize=(15, 12))
axes = axes.ravel()

for i, col in enumerate(column_names[:-1]):  # Excluir la columna de calidad
    # Distribución completa
    axes[i].hist(df[col], alpha=0.5, label='Todos los vinos', bins=20, color='blue')
    # Distribución de alta calidad
    axes[i].hist(vinos_alta_calidad[col], alpha=0.5, label='Calidad ≥ 7', bins=20, color='red')
    axes[i].set_title(f'Distribución de {col}')
    axes[i].legend()

plt.tight_layout()
plt.show()

# Correlación con la calidad
correlaciones = df.corr()['Calidad'].sort_values(ascending=False)
print("\nCorrelación de características con la calidad:")
print(correlaciones)

# Heatmap de correlaciones
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', center=0)
plt.title('Mapa de calor de correlaciones entre características')
plt.tight_layout()
plt.show()

# Valores objetivo específicos para calidad ≈ 8
print("\nValores recomendados para calidad ≈ 8:")
for col in promedios_alta_calidad.index:
    if col != 'Calidad':
        print(f"{col}: {promedios_alta_calidad[col]:.2f}")

# Análisis de rangos para cada característica en vinos de alta calidad
print("\nRangos para vinos de calidad ≥ 8:")
for col in column_names[:-1]:
    min_val = vinos_alta_calidad[col].min()
    max_val = vinos_alta_calidad[col].max()
    print(f"{col}: {min_val:.2f} - {max_val:.2f}")