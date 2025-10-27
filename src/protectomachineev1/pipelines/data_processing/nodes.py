import pandas as pd
import numpy as np
import re
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


def _parse_price(price_series: pd.Series) -> pd.Series:
    """Convierte precios de formato '$123.00' a float."""
    return price_series.str.replace('$', '').str.replace(',', '').astype(float)


def _parse_boolean(boolean_series: pd.Series) -> pd.Series:
    """Convierte 't'/'f' a True/False."""
    return boolean_series.map({'t': True, 'f': False})


def _clean_numeric_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Limpia columnas numéricas convirtiendo strings a float."""
    df_cleaned = df.copy()
    for col in columns:
        if col in df_cleaned.columns:
            # Convierte a numeric, los valores inválidos se vuelven NaN
            df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
    return df_cleaned


def preprocess_listings(listings: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocesa los datos de listings de Airbnb.
    
    Args:
        listings: DataFrame con datos raw de listings
        
    Returns:
        DataFrame con listings procesados
    """
    logger.info(f"Procesando {len(listings)} listings")
    
    df = listings.copy()
    
    # 1. Limpiar precio
    if 'price' in df.columns:
        df['price_cleaned'] = _parse_price(df['price'])
        logger.info(f"Precios procesados. Rango: ${df['price_cleaned'].min():.2f} - ${df['price_cleaned'].max():.2f}")
    
    # 2. Procesar columnas booleanas
    boolean_cols = ['host_is_superhost', 'instant_bookable', 'host_has_profile_pic', 
                   'host_identity_verified', 'is_location_exact', 'has_availability']
    
    for col in boolean_cols:
        if col in df.columns:
            df[f'{col}_cleaned'] = _parse_boolean(df[col])
    
    # 3. Limpiar columnas numéricas
    numeric_cols = ['accommodates', 'bathrooms', 'bedrooms', 'beds', 'minimum_nights',
                   'maximum_nights', 'availability_365', 'number_of_reviews', 
                   'review_scores_rating', 'calculated_host_listings_count']
    
    df = _clean_numeric_columns(df, numeric_cols)
    
    # 4. Limpiar precios adicionales
    price_cols = ['weekly_price', 'monthly_price', 'security_deposit', 'cleaning_fee', 'extra_people']
    for col in price_cols:
        if col in df.columns:
            df[f'{col}_cleaned'] = _parse_price(df[col].fillna('$0.00'))
    
    # 5. Crear features categóricas simplificadas
    if 'property_type' in df.columns:
        # Agrupar property types menos comunes
        property_counts = df['property_type'].value_counts()
        common_properties = property_counts[property_counts >= 50].index
        df['property_type_grouped'] = df['property_type'].where(
            df['property_type'].isin(common_properties), 'Other'
        )
    
    # 6. Feature engineering básico
    if 'amenities' in df.columns:
        # Contar amenities
        df['amenities_count'] = df['amenities'].str.count(',') + 1
        df['amenities_count'] = df['amenities_count'].fillna(0)
    
    logger.info(f"Preprocesamiento completado. Shape final: {df.shape}")
    return df


def process_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """
    Procesa datos de reviews para crear features agregadas.
    
    Args:
        reviews: DataFrame con reviews raw
        
    Returns:
        DataFrame con métricas de reviews por listing
    """
    logger.info(f"Procesando {len(reviews)} reviews")
    
    # Convertir fecha
    reviews['date'] = pd.to_datetime(reviews['date'])
    
    # Agregar por listing_id
    reviews_agg = reviews.groupby('listing_id').agg({
        'id': 'count',  # número total de reviews
        'date': ['min', 'max'],  # primera y última review
        'comments': 'count'  # reviews con comentarios
    }).reset_index()
    
    # Flatten column names
    reviews_agg.columns = ['listing_id', 'total_reviews', 'first_review_date', 
                          'last_review_date', 'reviews_with_comments']
    
    # Calcular días desde primera review
    reviews_agg['days_since_first_review'] = (
        pd.Timestamp.now() - reviews_agg['first_review_date']
    ).dt.days
    
    # Calcular reviews por mes
    reviews_agg['reviews_per_month'] = (
        reviews_agg['total_reviews'] / 
        (reviews_agg['days_since_first_review'] / 30.44)
    ).fillna(0)
    
    logger.info(f"Reviews agregadas. {len(reviews_agg)} listings con reviews")
    return reviews_agg


def create_model_input_table(listings_preprocessed: pd.DataFrame, 
                           reviews_processed: pd.DataFrame) -> pd.DataFrame:
    """
    Combina listings y reviews procesados para crear tabla final del modelo.
    
    Args:
        listings_preprocessed: Listings procesados
        reviews_processed: Reviews agregados por listing
        
    Returns:
        DataFrame listo para machine learning
    """
    logger.info("Creando tabla de entrada para el modelo")
    
    # Merge listings con reviews
    model_data = listings_preprocessed.merge(
        reviews_processed, 
        left_on='id', 
        right_on='listing_id', 
        how='left'
    )
    
    # Seleccionar columnas para el modelo
    feature_columns = [
        'id', 'price_cleaned', 'property_type_grouped', 'room_type',
        'accommodates', 'bathrooms', 'bedrooms', 'beds',
        'minimum_nights', 'availability_365', 'review_scores_rating',
        'host_is_superhost_cleaned', 'instant_bookable_cleaned',
        'calculated_host_listings_count', 'amenities_count',
        'total_reviews', 'reviews_per_month'
    ]
    
    # Filtrar solo columnas que existen
    available_columns = [col for col in feature_columns if col in model_data.columns]
    model_data_filtered = model_data[available_columns].copy()
    
    # Filtrar registros válidos para ML
    # Eliminar listings sin precio o con precio = 0
    if 'price_cleaned' in model_data_filtered.columns:
        model_data_filtered = model_data_filtered[
            (model_data_filtered['price_cleaned'] > 0) & 
            (model_data_filtered['price_cleaned'] < 10000)  # Eliminar outliers extremos
        ]
    
    # Rellenar NaN en reviews
    review_cols = ['total_reviews', 'reviews_per_month']
    for col in review_cols:
        if col in model_data_filtered.columns:
            model_data_filtered[col] = model_data_filtered[col].fillna(0)
    
    logger.info(f"Tabla del modelo creada. Shape: {model_data_filtered.shape}")
    return model_data_filtered
