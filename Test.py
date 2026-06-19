import pickle

with open("model_voitures.pkl", "rb") as f:
    model = pickle.load(f)

print(type(model))