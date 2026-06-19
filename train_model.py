import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

df = pd.read_csv(
    r"C:\Users\ahmadissa\.cache\kagglehub\datasets\austinreese\craigslist-carstrucks-data\versions\10\vehicles.csv"
)

print(df.columns)

df = df[["price", "year", "odometer", "manufacturer", "fuel", "transmission"]]
df = df.dropna()

# encodage simple temporaire (IMPORTANT)
from sklearn.preprocessing import LabelEncoder

le_manufacturer = LabelEncoder()
le_fuel = LabelEncoder()
le_transmission = LabelEncoder()

df["manufacturer"] = le_manufacturer.fit_transform(df["manufacturer"].astype(str))
df["fuel"] = le_fuel.fit_transform(df["fuel"].astype(str))
df["transmission"] = le_transmission.fit_transform(df["transmission"].astype(str))

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=25, max_depth=8, random_state=42)
model.fit(X_train, y_train)

# sauvegarde modèle
pickle.dump(model, open("model_voitures.pkl", "wb"))

# sauvegarde encodeurs
pickle.dump(le_manufacturer, open("enc_manufacturer.pkl", "wb"))
pickle.dump(le_fuel, open("enc_fuel.pkl", "wb"))
pickle.dump(le_transmission, open("enc_transmission.pkl", "wb"))

print("MODEL + ENCODERS OK")