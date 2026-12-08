import mysql.connector

def connect_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="Murali@543311",
        database="ecovision"
    )

def save_prediction(image_name, waste_type, confidence):
    conn = connect_db()
    cursor = conn.cursor()

    query = """
    INSERT INTO prediction_history
    (image_name, waste_type, confidence)
    VALUES (%s, %s, %s)
    """

    cursor.execute(query, (image_name, waste_type, confidence))
    conn.commit()

    cursor.close()
    conn.close()


def get_history():
    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM prediction_history ORDER BY prediction_date DESC"
    )

    records = cursor.fetchall()

    cursor.close()
    conn.close()

    return records

