import sqlite3

db_path = "data/northwind.sqlite"
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

print(" Setting up  Database Views")

basic_views = [
    "CREATE VIEW IF NOT EXISTS orders AS SELECT * FROM Orders;",
    "CREATE VIEW IF NOT EXISTS order_items AS SELECT * FROM \"Order Details\";",
    "CREATE VIEW IF NOT EXISTS products AS SELECT * FROM Products;",
    "CREATE VIEW IF NOT EXISTS customers AS SELECT * FROM Customers;",
    "CREATE VIEW IF NOT EXISTS categories AS SELECT * FROM Categories;",
    "CREATE VIEW IF NOT EXISTS suppliers AS SELECT * FROM Suppliers;"
]

for cmd in basic_views:
    cursor.execute(cmd)

cursor.execute("DROP VIEW IF EXISTS order_details_extended;")
