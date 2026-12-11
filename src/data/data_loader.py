
import pandas as pd
from config.database import get_connection

def load_data():

    engine = get_connection()

    query = "SELECT * FROM stc_db"

    with engine.connect() as connection:
        df = pd.read_sql(query, connection)

    engine.dispose()

    return df
