import glob
import json
import os

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image


# Définir la taille des images et la taille du batch
img_size = (224, 224)
batch_size = 16
model_path = "mon_modele.keras"
corrections_file = "corrections.json"
classes = ["baissier", "haussier"]


def create_model():
    """Construit le CNN de base pour classer baissier/haussier."""
    model = models.Sequential([
        layers.Rescaling(1.0 / 255, input_shape=(224, 224, 3)),
        layers.Conv2D(16, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(2, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_train_dataset():
    """Charge les images d'entraînement depuis dataset/ avec labels one-hot."""
    return tf.keras.utils.image_dataset_from_directory(
        "dataset",
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
    )


def load_or_train_model(train_if_missing=False):
    """Charge le modèle existant, ou l'entraîne si demandé et absent."""
    if os.path.exists(model_path):
        print("Modèle chargé depuis le fichier.")
        return tf.keras.models.load_model(model_path)

    if not train_if_missing:
        print("Aucun modèle trouvé. Lance le mode complet pour entraîner un modèle.")
        return None

    print("Aucun modèle trouvé, entraînement initial en cours...")
    train_ds = load_train_dataset()
    model = create_model()
    model.summary()
    model.fit(train_ds, epochs=25)
    model.save(model_path)
    print("Modèle entraîné et sauvegardé.")
    return model


def preprocess_image(img_path):
    """Prépare une image pour la prédiction (resize + niveaux de gris + égalisation)."""
    img = image.load_img(img_path, target_size=img_size)
    img_array = image.img_to_array(img)
    img_gray = cv2.cvtColor(img_array.astype("uint8"), cv2.COLOR_RGB2GRAY)
    img_eq = cv2.equalizeHist(img_gray)
    img_eq_rgb = cv2.cvtColor(img_eq, cv2.COLOR_GRAY2RGB)
    return np.expand_dims(img_eq_rgb, axis=0) / 255.0


def load_corrections():
    """Lit les corrections déjà enregistrées dans corrections.json."""
    if os.path.exists(corrections_file):
        with open(corrections_file, "r") as f:
            return json.load(f)
    return []


def save_corrections(corrections):
    """Sauvegarde la liste des corrections sur disque."""
    with open(corrections_file, "w") as f:
        json.dump(corrections, f)


def run_predictions(model, ask_corrections=False):
    """Lance les prédictions sur dataset/test*.png (avec corrections optionnelles)."""
    test_files = glob.glob("dataset/test*.png")
    if not test_files:
        print("Aucune image test*.png trouvée dans dataset.")
        return []

    corrections = load_corrections() if ask_corrections else []

    for img_path in test_files:
        print(f"\nImage : {img_path}")
        # Prétraitement puis inférence
        img_array = preprocess_image(img_path)
        prediction = model.predict(img_array, verbose=0)
        resultat = classes[np.argmax(prediction)]
        print("Résultat :", resultat)

        if ask_corrections:
            # En mode complet, on laisse l'utilisateur valider/corriger la prédiction
            reponse = input("La prédiction est-elle correcte ? (yes/no) : ").strip().lower()
            if reponse == "no":
                bonne_classe = input("Quelle est la bonne classe ? (baissier/haussier) : ").strip().lower()
                if bonne_classe in classes:
                    corrections.append({"img_path": img_path, "label": bonne_classe})
                    save_corrections(corrections)
                    print("Correction sauvegardée.")

    return corrections


def retrain_with_corrections(model, train_ds, corrections):
    """Réentraîne rapidement le modèle avec le dataset + les corrections utilisateur."""
    if not corrections:
        print("Aucune correction à appliquer. Pas de réentraînement.")
        return

    print("\nRéentraînement sur le dataset complet + corrections...")

    x_c = []
    y_c = []
    # Convertit les corrections en tableaux d'entraînement
    for corr in corrections:
        img_array = preprocess_image(corr["img_path"])[0]
        x_c.append(img_array)
        y_c.append([1, 0] if corr["label"] == "baissier" else [0, 1])
    x_c = np.array(x_c)
    y_c = np.array(y_c)

    x_train = []
    y_train = []
    # Récupère le dataset initial en numpy pour fusionner avec les corrections
    for images, labels in train_ds:
        x_train.append(images.numpy())
        y_train.append(labels.numpy())
    x_train = np.concatenate(x_train, axis=0)
    y_train = np.concatenate(y_train, axis=0)

    x_train = np.concatenate([x_train, x_c], axis=0)
    y_train = np.concatenate([y_train, y_c], axis=0)

    model.fit(x_train, y_train, epochs=5, verbose=1)
    model.save(model_path)
    print("Modèle mis à jour et sauvegardé.")


def main():
    """Point d'entrée avec un menu simple : prédictions seules ou mode complet."""
    print("\n=== Menu ===")
    print("1 - Lancer l'algo (prédictions uniquement)")
    print("2 - Mode complet (entraînement + corrections + réentraînement)")
    choix = input("Choix (1/2) [1] : ").strip() or "1"

    if choix == "1":
        model = load_or_train_model(train_if_missing=False)
        if model is not None:
            run_predictions(model, ask_corrections=False)
        return

    if choix == "2":
        train_ds = load_train_dataset()
        model = load_or_train_model(train_if_missing=True)
        corrections = run_predictions(model, ask_corrections=True)
        retrain_with_corrections(model, train_ds, corrections)
        return

    print("Choix invalide. Relance le script et choisis 1 ou 2.")


if __name__ == "__main__":
    main()