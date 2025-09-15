import pandas as pd
from protectomachineev1.pipelines.data_processing.nodes import preprocess_listings, create_model_input_table, save_model_input_table

# Carga tus datos originales (ajusta rutas si es necesario)
listings = pd.read_csv("data/01_raw/listings.csv")
reviews = pd.read_csv("data/01_raw/reviews.csv")

# Preprocesa
listings_processed = preprocess_listings(listings)
model_input_table = create_model_input_table(listings_processed, reviews)

# Guarda en Parquet para Kedro
save_model_input_table(model_input_table)
print("model_input_table.parquet creado exitosamente")