
from sqlalchemy import create_engine

def get_connection():

    engine = create_engine(
        "mysql+mysqlconnector://root:2905@localhost/stc"
    )

    return engine
