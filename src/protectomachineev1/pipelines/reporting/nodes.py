"""
Nodos de reporting para proyecto Airbnb Seattle
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
from typing import Any
import logging

logger = logging.getLogger(__name__)


def create_price_distribution_plot(listings: pd.DataFrame) -> go.Figure:
    """
    Crea gráfico de distribución de precios por tipo de propiedad y habitación.
    
    Args:
        listings: DataFrame con listings procesados
        
    Returns:
        Figura de Plotly con distribución de precios
    """
    logger.info("Creando gráfico de distribución de precios")
    
    # Filtrar precios válidos
    if 'price_cleaned' in listings.columns:
        price_col = 'price_cleaned'
    else:
        # Convertir price si es necesario
        listings['price_temp'] = listings['price'].str.replace('$', '').str.replace(',', '').astype(float)
        price_col = 'price_temp'
    
    # Filtrar outliers extremos para mejor visualización
    price_data = listings[
        (listings[price_col] > 0) & 
        (listings[price_col] < listings[price_col].quantile(0.99))
    ].copy()
    
    # Crear subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Distribución de Precios por Tipo de Habitación',
            'Precios por Tipo de Propiedad',
            'Distribución General de Precios',
            'Top 10 Vecindarios por Precio Promedio'
        ),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # 1. Box plot por room_type
    if 'room_type' in price_data.columns:
        for i, room_type in enumerate(price_data['room_type'].unique()):
            room_data = price_data[price_data['room_type'] == room_type]
            fig.add_trace(
                go.Box(
                    y=room_data[price_col],
                    name=room_type,
                    boxpoints='outliers'
                ),
                row=1, col=1
            )
    
    # 2. Violin plot por property_type (top 5)
    if 'property_type' in price_data.columns:
        top_properties = price_data['property_type'].value_counts().head(5).index
        for prop_type in top_properties:
            prop_data = price_data[price_data['property_type'] == prop_type]
            fig.add_trace(
                go.Violin(
                    y=prop_data[price_col],
                    name=prop_type,
                    box_visible=True
                ),
                row=1, col=2
            )
    
    # 3. Histograma general
    fig.add_trace(
        go.Histogram(
            x=price_data[price_col],
            nbinsx=50,
            name='Distribución de Precios'
        ),
        row=2, col=1
    )
    
    # 4. Top vecindarios por precio
    if 'neighbourhood_cleansed' in price_data.columns:
        neighborhood_avg = price_data.groupby('neighbourhood_cleansed')[price_col].mean().nlargest(10)
        fig.add_trace(
            go.Bar(
                x=neighborhood_avg.values,
                y=neighborhood_avg.index,
                orientation='h',
                name='Precio Promedio'
            ),
            row=2, col=2
        )
    
    fig.update_layout(
        title_text="Análisis de Distribución de Precios - Airbnb Seattle",
        showlegend=False,
        height=800
    )
    
    logger.info("Gráfico de distribución de precios creado")
    return fig


def create_neighborhood_analysis_plot(listings: pd.DataFrame) -> go.Figure:
    """
    Crea análisis de vecindarios con métricas clave.
    
    Args:
        listings: DataFrame con listings procesados
        
    Returns:
        Figura de Plotly con análisis de vecindarios
    """
    logger.info("Creando gráfico de análisis de vecindarios")
    
    # Preparar datos
    if 'price_cleaned' in listings.columns:
        price_col = 'price_cleaned'
    else:
        listings['price_temp'] = listings['price'].str.replace('$', '').str.replace(',', '').astype(float)
        price_col = 'price_temp'
    
    # Agregar por vecindario
    if 'neighbourhood_cleansed' in listings.columns:
        neighborhood_stats = listings.groupby('neighbourhood_cleansed').agg({
            price_col: ['mean', 'median', 'count'],
            'review_scores_rating': 'mean',
            'availability_365': 'mean'
        }).round(2)
        
        # Flatten column names
        neighborhood_stats.columns = ['price_mean', 'price_median', 'listing_count', 'avg_rating', 'avg_availability']
        neighborhood_stats = neighborhood_stats.reset_index()
        
        # Filtrar vecindarios con al menos 10 listings
        neighborhood_stats = neighborhood_stats[neighborhood_stats['listing_count'] >= 10]
        
        # Crear scatter plot
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=neighborhood_stats['price_mean'],
            y=neighborhood_stats['avg_rating'],
            mode='markers',
            marker=dict(
                size=neighborhood_stats['listing_count']/2,
                color=neighborhood_stats['avg_availability'],
                colorscale='Viridis',
                colorbar=dict(title="Disponibilidad Promedio"),
                opacity=0.7
            ),
            text=neighborhood_stats['neighbourhood_cleansed'],
            hovertemplate=(
                '<b>%{text}</b><br>' +
                'Precio Promedio: $%{x:.0f}<br>' +
                'Rating Promedio: %{y:.1f}<br>' +
                'Número de Listings: %{marker.size}<br>' +
                '<extra></extra>'
            )
        ))
        
        fig.update_layout(
            title="Análisis de Vecindarios: Precio vs Rating vs Disponibilidad",
            xaxis_title="Precio Promedio ($)",
            yaxis_title="Rating Promedio",
            showlegend=False
        )
    else:
        # Fallback simple si no hay datos de vecindario
        fig = go.Figure()
        fig.add_annotation(
            text="Datos de vecindario no disponibles",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
    
    logger.info("Gráfico de análisis de vecindarios creado")
    return fig


def create_model_performance_plot(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> plt.Figure:
    """
    Crea gráfico de rendimiento del modelo de predicción de precios.
    
    Args:
        model: Modelo entrenado
        X_test: Features de test
        y_test: Target de test
        
    Returns:
        Figura de matplotlib con métricas del modelo
    """
    logger.info("Creando gráfico de rendimiento del modelo")
    
    # Hacer predicciones
    y_pred = model.predict(X_test)
    
    # Crear figura con subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Rendimiento del Modelo de Predicción de Precios', fontsize=16)
    
    # 1. Predicted vs Actual
    axes[0, 0].scatter(y_test, y_pred, alpha=0.5)
    axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Precio Real')
    axes[0, 0].set_ylabel('Precio Predicho')
    axes[0, 0].set_title('Predicciones vs Valores Reales')
    
    # 2. Residuals
    residuals = y_test - y_pred
    axes[0, 1].scatter(y_pred, residuals, alpha=0.5)
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('Precio Predicho')
    axes[0, 1].set_ylabel('Residuales')
    axes[0, 1].set_title('Gráfico de Residuales')
    
    # 3. Distribution of residuals
    axes[1, 0].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    axes[1, 0].set_xlabel('Residuales')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].set_title('Distribución de Residuales')
    
    # 4. Feature importance (si es Random Forest)
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_names = X_test.columns
        indices = np.argsort(importances)[::-1][:10]  # Top 10 features
        
        axes[1, 1].bar(range(len(indices)), importances[indices])
        axes[1, 1].set_xticks(range(len(indices)))
        axes[1, 1].set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')
        axes[1, 1].set_title('Top 10 Features Más Importantes')
        axes[1, 1].set_ylabel('Importancia')
    else:
        axes[1, 1].text(0.5, 0.5, 'Feature Importance\nno disponible para este modelo', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Importancia de Features')
    
    plt.tight_layout()
    
    logger.info("Gráfico de rendimiento del modelo creado")
    return fig
