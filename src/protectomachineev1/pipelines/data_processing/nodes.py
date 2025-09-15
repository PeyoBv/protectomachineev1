import pandas as pd


def _is_true(x: pd.Series) -> pd.Series:
    return x == "t"

def _parse_percentage(x: pd.Series) -> pd.Series:
    x = x.str.replace("%", "")
    x = x.astype(float) / 100
    return x

def _parse_money(x: pd.Series) -> pd.Series:
    x = x.str.replace("$", "").str.replace(",", "")
    x = x.astype(float)
    return x

def preprocess_listings(listings: pd.DataFrame) -> pd.DataFrame:
    """Preprocesa los datos de los listados."""
    listings["iata_approved"] = _is_true(listings["iata_approved"])
    listings["company_rating"] = _parse_percentage(listings["company_rating"])
    return listings

def create_model_input_table(listings: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    """
    Combina los datos de listados y reviews para crear la tabla de entrada al modelo.
    """
    # Merge de reviews con listings usando company_id
    model_input_table = reviews.merge(listings, left_on="id", right_on="id")
    # Eliminamos filas con valores nulos
    model_input_table = model_input_table.dropna()
    return model_input_table

def save_model_input_table(df: pd.DataFrame, path: str = "data/03_primary/model_input_table.parquet"):
    """
    Guarda la tabla de entrada al modelo en formato Parquet.
    """
    df.to_parquet(path, index=False)
