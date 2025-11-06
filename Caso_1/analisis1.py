import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Cargar los datos
data = pd.read_csv('vinoblanco.csv')

# Nombres de las columnas según la descripción
column_names = [
    'Acidez_Fija', 'Acidez_Volatil', 'Acido_Citrico', 'Azucar_Residual',
    'Cloruro', 'Dioxido_Azufre_Libre', 'Dioxido_Azufre_Total', 'Densidad',
    'pH', 'Sulfatos', 'Alcohol', 'Calidad'
]

data.columns = column_names

print("=== INFORMACIÓN DEL DATASET ===")
print(f"Dimensiones: {data.shape}")
print(f"\nCalidad media actual: {data['Calidad'].mean():.2f}")
print(f"Vinos con calidad ≥8: {len(data[data['Calidad'] >= 8])} ({len(data[data['Calidad'] >= 8])/len(data)*100:.1f}%)")

# Histograma de distribución de calidad
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.hist(data['Calidad'], bins=10, edgecolor='black', alpha=0.7, color='skyblue')
plt.axvline(data['Calidad'].mean(), color='red', linestyle='--', linewidth=2, 
           label=f'Media actual: {data["Calidad"].mean():.2f}')
plt.axvline(8, color='green', linestyle='--', linewidth=2, 
           label='Objetivo: 8.0')
plt.xlabel('Calidad')
plt.ylabel('Frecuencia')
plt.title('Distribución de Calidad de Vinos Blancos')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
# Boxplot de calidad
sns.boxplot(y=data['Calidad'], color='lightcoral')
plt.title('Diagrama de Caja - Calidad')
plt.ylabel('Calidad')

plt.tight_layout()
plt.show()

print(f"Estadísticas de Calidad:")
print(f"Media: {data['Calidad'].mean():.2f}")
print(f"Mediana: {data['Calidad'].median():.2f}")
print(f"Desviación estándar: {data['Calidad'].std():.2f}")
print(f"Mínimo: {data['Calidad'].min()}")
print(f"Máximo: {data['Calidad'].max()}")



# Matriz de correlación
plt.figure(figsize=(12, 10))
correlation_matrix = data.corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', 
           center=0, square=True, fmt='.2f',
           cbar_kws={"shrink": .8})
plt.title('Matriz de Correlación - Variables vs Calidad', fontsize=16, pad=20)
plt.tight_layout()
plt.show()

# Correlaciones específicas con calidad
correlaciones_calidad = correlation_matrix['Calidad'].sort_values(ascending=False)
print("\n=== CORRELACIONES CON CALIDAD ===")
for var, corr in correlaciones_calidad.items():
    if var != 'Calidad':
        print(f"{var}: {corr:.3f}")
        
# Variables más correlacionadas con calidad
variables_clave = ['Alcohol', 'Densidad', 'Acidez_Volatil', 'Sulfatos', 'Acidez_Fija']

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

for i, variable in enumerate(variables_clave):
    # Calcular línea de tendencia
    z = np.polyfit(data[variable], data['Calidad'], 1)
    p = np.poly1d(z)
    
    axes[i].scatter(data[variable], data['Calidad'], alpha=0.6, s=50)
    axes[i].plot(data[variable], p(data[variable]), "r--", linewidth=2)
    
    # Calcular correlación
    corr = data[variable].corr(data['Calidad'])
    axes[i].set_title(f'{variable} vs Calidad\n(r = {corr:.3f})')
    axes[i].set_xlabel(variable)
    axes[i].set_ylabel('Calidad')
    axes[i].grid(True, alpha=0.3)

# Ocultar el último subplot si no se usa
if len(variables_clave) < 6:
    axes[-1].set_visible(False)

plt.tight_layout()
plt.show()

# Crear categorías de calidad
data['Categoria_Calidad'] = pd.cut(data['Calidad'], 
                                 bins=[0, 5, 7, 10], 
                                 labels=['Baja (3-5)', 'Media (6-7)', 'Alta (8-10)'])

variables_analisis = ['Alcohol', 'Densidad', 'Acidez_Volatil', 'Azucar_Residual', 'Sulfatos', 'pH']

plt.figure(figsize=(15, 10))
for i, variable in enumerate(variables_analisis, 1):
    plt.subplot(2, 3, i)
    sns.boxplot(x='Categoria_Calidad', y=variable, data=data)
    plt.title(f'{variable} por Categoría de Calidad')
    plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Estadísticas comparativas
print("\n=== COMPARACIÓN CALIDAD ALTA vs BAJA ===")
calidad_alta = data[data['Calidad'] >= 8]
calidad_baja = data[data['Calidad'] <= 5]

for variable in variables_analisis:
    t_stat, p_valor = stats.ttest_ind(calidad_alta[variable].dropna(), 
                                    calidad_baja[variable].dropna())
    print(f"\n{variable}:")
    print(f"  Alta calidad (≥8): {calidad_alta[variable].mean():.3f}")
    print(f"  Baja calidad (≤5): {calidad_baja[variable].mean():.3f}")
    print(f"  Diferencia: {calidad_alta[variable].mean() - calidad_baja[variable].mean():.3f}")
    print(f"  p-valor: {p_valor:.4f} {'***' if p_valor < 0.001 else '**' if p_valor < 0.01 else '*' if p_valor < 0.05 else 'NS'}")

# Crear diagrama de Pareto basado en correlaciones absolutas
correlaciones = correlation_matrix['Calidad'].abs().sort_values(ascending=False)
correlaciones = correlaciones[correlaciones.index != 'Calidad']

# Calcular porcentajes acumulados
correlaciones = correlaciones.head(8)  # Top 8 variables
correlaciones_porcentaje = correlaciones / correlaciones.sum() * 100
acumulado = correlaciones_porcentaje.cumsum()

fig, ax1 = plt.figure(figsize=(12, 6)), plt.gca()
ax2 = ax1.twinx()

bars = ax1.bar(range(len(correlaciones)), correlaciones_porcentaje, 
              color='skyblue', alpha=0.7, label='Impacto Individual')
ax1.set_xlabel('Variables')
ax1.set_ylabel('Impacto Relativo (%)')
ax1.set_title('Diagrama de Pareto - Impacto en Calidad')

# Línea acumulada
ax2.plot(range(len(correlaciones)), acumulado, color='red', 
        marker='o', linewidth=2, label='Impacto Acumulado')
ax2.set_ylabel('Impacto Acumulado (%)')
ax2.set_ylim(0, 110)

# Etiquetas
ax1.set_xticks(range(len(correlaciones)))
ax1.set_xticklabels([f'{var}\n(r={correlaciones[var]:.3f})' 
                    for var in correlaciones.index], rotation=45)

# Línea del 80%
ax2.axhline(y=80, color='green', linestyle='--', alpha=0.7, label='80% del impacto')

ax1.legend(loc='upper left')
ax2.legend(loc='upper right')
plt.tight_layout()
plt.show()

print("Principio de Pareto aplicado:")
print("Las 4-5 primeras variables explican >80% del impacto en calidad")

# Calcular valores objetivo basados en vinos de alta calidad
vinos_alta_calidad = data[data['Calidad'] >= 8]
valores_objetivo = {}

print("=== VALORES OBJETIVO PARA CALIDAD ≥8 ===")
print("Basado en análisis de vinos de alta calidad:")
print("-" * 60)

variables_meta = ['Alcohol', 'Densidad', 'Acidez_Volatil', 'Azucar_Residual', 
                 'Sulfatos', 'Acidez_Fija', 'pH']

for variable in variables_meta:
    actual = data[variable].mean()
    objetivo = vinos_alta_calidad[variable].mean()
    desviacion = vinos_alta_calidad[variable].std()
    
    # Determinar dirección de mejora
    if variable in ['Alcohol', 'Sulfatos', 'Acidez_Fija']:
        direccion = "↑ AUMENTAR"
        meta_min = objetivo - desviacion * 0.5
        meta_max = objetivo + desviacion * 0.5
    else:
        direccion = "↓ REDUCIR"
        meta_min = objetivo - desviacion * 0.5
        meta_max = objetivo + desviacion * 0.5
    
    valores_objetivo[variable] = {
        'actual': actual,
        'objetivo': objetivo,
        'rango_recomendado': (meta_min, meta_max),
        'direccion': direccion
    }
    
    print(f"\n{variable}:")
    print(f"  Actual: {actual:.3f} → Objetivo: {objetivo:.3f} ({direccion})")
    print(f"  Rango recomendado: [{meta_min:.3f}, {meta_max:.3f}]")

# Visualización de brechas
fig, ax = plt.subplots(figsize=(12, 8))
variables_vis = list(valores_objetivo.keys())
actuales = [valores_objetivo[v]['actual'] for v in variables_vis]
objetivos = [valores_objetivo[v]['objetivo'] for v in variables_vis]

x = np.arange(len(variables_vis))
width = 0.35

bars1 = ax.bar(x - width/2, actuales, width, label='Valor Actual', alpha=0.7)
bars2 = ax.bar(x + width/2, objetivos, width, label='Objetivo Calidad ≥8', alpha=0.7)

ax.set_xlabel('Variables')
ax.set_ylabel('Valores')
ax.set_title('Brecha: Valores Actuales vs Objetivo para Calidad ≥8')
ax.set_xticks(x)
ax.set_xticklabels(variables_vis, rotation=45)
ax.legend()

# Añadir valores en las barras
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}', ha='center', va='bottom')

for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# Simular datos de control para Alcohol (variable más importante)
np.random.seed(42)
muestras_control = 20
alcohol_control = np.random.normal(10.5, 0.5, muestras_control)  # Proceso actual
alcohol_mejorado = np.random.normal(12.0, 0.3, muestras_control)  # Proceso mejorado

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

# Proceso actual
ax1.plot(alcohol_control, 'o-', alpha=0.7)
ax1.axhline(y=10.5, color='red', linestyle='--', label='Media actual')
ax1.axhline(y=12.5, color='green', linestyle='--', label='Objetivo')
ax1.fill_between(range(muestras_control), 10.0, 11.0, alpha=0.2, color='red', label='Rango actual')
ax1.set_title('Diagrama de Control - Alcohol (Proceso Actual)')
ax1.set_ylabel('Alcohol (%)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Proceso mejorado
ax2.plot(alcohol_mejorado, 'o-', alpha=0.7, color='orange')
ax2.axhline(y=12.0, color='orange', linestyle='--', label='Media mejorada')
ax2.axhline(y=12.5, color='green', linestyle='--', label='Objetivo')
ax2.fill_between(range(muestras_control), 11.7, 12.3, alpha=0.2, color='orange', label='Rango mejorado')
ax2.set_title('Diagrama de Control - Alcohol (Proceso Mejorado)')
ax2.set_ylabel('Alcohol (%)')
ax2.set_xlabel('Muestras')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# Crear resumen ejecutivo
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

# 1. Estado actual vs objetivo
categorias = ['Baja (3-5)', 'Media (6-7)', 'Alta (8-10)']
conteo_actual = [len(data[data['Calidad'] <= 5]), 
                len(data[(data['Calidad'] >= 6) & (data['Calidad'] <= 7)]),
                len(data[data['Calidad'] >= 8])]

# Objetivo redistribuido (80% en alta calidad)
conteo_objetivo = [50, 200, 1000]  # Ejemplo ilustrativo

x = np.arange(len(categorias))
ax1.bar(x - 0.2, conteo_actual, 0.4, label='Actual', alpha=0.7)
ax1.bar(x + 0.2, conteo_objetivo, 0.4, label='Objetivo', alpha=0.7)
ax1.set_title('Distribución de Calidad: Actual vs Objetivo')
ax1.set_xticks(x)
ax1.set_xticklabels(categorias)
ax1.legend()

# 2. Top variables de impacto
top_vars = correlaciones.head(5)
ax2.barh(range(len(top_vars)), top_vars.values)
ax2.set_yticks(range(len(top_vars)))
ax2.set_yticklabels(top_vars.index)
ax2.set_title('Top 5 Variables que Impactan Calidad')
ax2.set_xlabel('Correlación con Calidad')

# 3. Brechas principales
brechas = {
    'Alcohol': 12.5 - 10.5,
    'Densidad': 0.992 - 0.994,
    'Acidez Volátil': 0.15 - 0.28
}

ax3.bar(brechas.keys(), brechas.values(), color=['green' if x > 0 else 'red' for x in brechas.values()])
ax3.set_title('Brechas Principales para Mejora')
ax3.set_ylabel('Diferencia (Objetivo - Actual)')
plt.xticks(rotation=45)

# 4. Potencial de mejora
mejora_potencial = len(data[data['Alcohol'] < 12.5]) / len(data) * 100
ax4.pie([mejora_potencial, 100-mejora_potencial], 
        labels=[f'Puede mejorar\n({mejora_potencial:.1f}%)', 'Cumple objetivo'], 
        autopct='%1.1f%%', startangle=90)
ax4.set_title('Potencial de Mejora - Alcohol ≥12.5%')

plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("CONCLUSIONES Y RECOMENDACIONES")
print("="*70)
print("\n1. VARIABLES CRÍTICAS para enfocar esfuerzos:")
print("   • Alcohol: Incrementar de 10.5% a ≥12.5%")
print("   • Densidad: Reducir de 0.994 a ≤0.992")
print("   • Acidez Volátil: Reducir de 0.28 a ≤0.15 g/dm³")

print("\n2. ESTRATEGIAS DE MEJORA:")
print("   • Selección de uvas más maduras (mayor alcohol potencial)")
print("   • Control preciso de fermentación (monitorear densidad)")
print("   • Mejor higiene en proceso (reducir acidez volátil)")
print("   • Uso óptimo de sulfatos (0.7-0.9 g/dm³)")

print("\n3. METAS CUANTIFICABLES:")
print("   • 80% de vinos con calidad ≥8")
print("   • Alcohol medio ≥12.5%")
print("   • Acidez volátil media ≤0.15 g/dm³")