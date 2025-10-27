"""
Pipeline de ingeniería de datos para proyecto Airbnb Seattle
"""
import pandas as pd
import numpy as np
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


def validate_and_clean_listings(listings: pd.DataFrame) -> pd.DataFrame:
    """
    Validación inicial y limpieza básica de datos de listings.
    
    Args:
        listings: DataFrame raw de listings
        
    Returns:
        DataFrame con validaciones básicas aplicadas
    """
    logger.info(f"Iniciando validación de {len(listings)} listings")
    
    df = listings.copy()
    initial_count = len(df)
    
    # 1. Eliminar registros completamente duplicados
    df = df.drop_duplicates()
    logger.info(f"Duplicados eliminados: {initial_count - len(df)}")
    
    # 2. Validar que tengan ID único
    df = df.dropna(subset=['id'])
    df = df.drop_duplicates(subset=['id'])
    
    # 3. Eliminar listings sin información básica crítica
    critical_columns = ['name', 'property_type', 'room_type', 'price']
    for col in critical_columns:
        if col in df.columns:
            initial_len = len(df)
            df = df.dropna(subset=[col])
            logger.info(f"Eliminados por {col} faltante: {initial_len - len(df)}")
    
    # 4. Validar formatos básicos
    if 'price' in df.columns:
        # Mantener solo precios que empiecen con $
        df = df[df['price'].str.startswith('$', na=False)]
    
    # 5. Validar rangos razonables para variables numéricas
    numeric_validations = {
        'accommodates': (1, 20),
        'minimum_nights': (1, 365),
        'maximum_nights': (1, 1095)  # 3 años máximo
    }
    
    for col, (min_val, max_val) in numeric_validations.items():
        if col in df.columns:
            initial_len = len(df)
            # Convertir a numérico primero
            df[col] = pd.to_numeric(df[col], errors='coerce')
            # Aplicar validación de rango
            df = df[(df[col] >= min_val) & (df[col] <= max_val) | df[col].isna()]
            logger.info(f"Eliminados por {col} fuera de rango [{min_val}-{max_val}]: {initial_len - len(df)}")
    
    logger.info(f"Validación completada. Registros finales: {len(df)} ({len(df)/initial_count*100:.1f}%)")
    return df


def validate_and_clean_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """
    Validación y limpieza de datos de reviews.
    
    Args:
        reviews: DataFrame raw de reviews
        
    Returns:
        DataFrame de reviews limpio
    """
    logger.info(f"Iniciando validación de {len(reviews)} reviews")
    
    df = reviews.copy()
    initial_count = len(df)
    
    # 1. Eliminar duplicados
    df = df.drop_duplicates()
    
    # 2. Validar que tengan listing_id y date
    df = df.dropna(subset=['listing_id', 'date'])
    
    # 3. Validar formato de fecha
    try:
        df['date'] = pd.to_datetime(df['date'])
        # Eliminar fechas futuras o muy antiguas (antes del 2008)
        today = pd.Timestamp.now()
        df = df[(df['date'] <= today) & (df['date'] >= '2008-01-01')]
    except Exception as e:
        logger.warning(f"Error procesando fechas: {e}")
    
    # 4. Validar IDs numéricos
    df['listing_id'] = pd.to_numeric(df['listing_id'], errors='coerce')
    df = df.dropna(subset=['listing_id'])
    
    logger.info(f"Reviews validadas: {len(df)} ({len(df)/initial_count*100:.1f}%)")
    return df


def validate_and_clean_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """
    Validación y limpieza de datos de calendar.
    
    Args:
        calendar: DataFrame raw de calendar
        
    Returns:
        DataFrame de calendar limpio
    """
    logger.info(f"Iniciando validación de {len(calendar)} registros de calendar")
    
    df = calendar.copy()
    initial_count = len(df)
    
    # 1. Eliminar duplicados
    df = df.drop_duplicates()
    
    # 2. Validar columnas esenciales
    df = df.dropna(subset=['listing_id', 'date'])
    
    # 3. Validar y convertir fecha
    try:
        df['date'] = pd.to_datetime(df['date'])
    except Exception as e:
        logger.warning(f"Error procesando fechas en calendar: {e}")
        df = df.dropna(subset=['date'])
    
    # 4. Validar columna available
    if 'available' in df.columns:
        df['available'] = df['available'].map({'t': True, 'f': False})
        df = df.dropna(subset=['available'])
    
    # 5. Validar precios si existen
    if 'price' in df.columns:
        # Mantener solo precios válidos o NaN
        valid_price_mask = (
            df['price'].isna() | 
            df['price'].str.startswith('$', na=False)
        )
        df = df[valid_price_mask]
    
    logger.info(f"Calendar validado: {len(df)} ({len(df)/initial_count*100:.1f}%)")
    return df


def create_data_quality_report(
    listings_clean: pd.DataFrame,
    reviews_clean: pd.DataFrame, 
    calendar_clean: pd.DataFrame
) -> Dict[str, Any]:
    """
    Crea reporte de calidad de datos.
    
    Args:
        listings_clean: Listings limpios
        reviews_clean: Reviews limpias
        calendar_clean: Calendar limpio
        
    Returns:
        Diccionario con métricas de calidad
    """
    logger.info("Generando reporte de calidad de datos")
    
    report = {
        'listings': {
            'total_records': len(listings_clean),
            'unique_ids': listings_clean['id'].nunique(),
            'missing_price_pct': listings_clean['price'].isna().mean() * 100,
            'property_types': listings_clean['property_type'].nunique(),
            'room_types': listings_clean['room_type'].nunique()
        },
        'reviews': {
            'total_records': len(reviews_clean),
            'unique_listings': reviews_clean['listing_id'].nunique(),
            'date_range': {
                'start': reviews_clean['date'].min().strftime('%Y-%m-%d'),
                'end': reviews_clean['date'].max().strftime('%Y-%m-%d')
            }
        },
        'calendar': {
            'total_records': len(calendar_clean),
            'unique_listings': calendar_clean['listing_id'].nunique(),
            'available_pct': calendar_clean['available'].mean() * 100 if 'available' in calendar_clean.columns else None
        }
    }
    
    logger.info("Reporte de calidad generado:")
    logger.info(f"  Listings: {report['listings']['total_records']} registros")
    logger.info(f"  Reviews: {report['reviews']['total_records']} registros") 
    logger.info(f"  Calendar: {report['calendar']['total_records']} registros")
    
    return report
