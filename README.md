# Chart IA

Petit projet de classification d'images de graphiques en 2 classes :
- `baissier`
- `haussier`

Le script principal `main.py` propose un menu simple :
- **1** : lancer uniquement les prédictions (sans correction, sans réentraînement)
- **2** : mode complet (entraînement initial si nécessaire + corrections + réentraînement)

---

## Prérequis

- Python 3.10+
- Windows PowerShell (commandes ci-dessous)
- Dépendances Python : TensorFlow, OpenCV, NumPy, Pillow

---

## Installation

Depuis le dossier du projet :

```powershell
cd C:\Users\Admin\Desktop\entrainement\chart_ia
```

### Option A — utiliser l'environnement déjà présent (`ia-env`)

```powershell
.\ia-env\Scripts\Activate.ps1
```

### Option B — créer un nouvel environnement virtuel

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Installer les dépendances :

```powershell
pip install tensorflow opencv-python numpy pillow
```

---

## Structure attendue

```text
chart_ia/
├─ main.py
├─ dataset/
│  ├─ baissier/
│  ├─ haussier/
│  └─ test*.png
├─ mon_modele.keras
├─ corrections.json
└─ bin/
   └─ haussier/
```

Notes :
- Les dossiers `dataset/baissier` et `dataset/haussier` servent à l'entraînement.
- Les images `dataset/test*.png` sont utilisées pour les prédictions de test.
- `mon_modele.keras` est le modèle sauvegardé.
- `corrections.json` stocke les corrections utilisateur en mode complet.

---

## Lancer le projet

```powershell
python main.py
```

Menu :
- `1` → **Prédictions uniquement**
  - charge le modèle existant
  - exécute les prédictions sur `dataset/test*.png`
  - ne demande pas de corrections
  - ne réentraîne pas le modèle
- `2` → **Mode complet**
  - entraîne un modèle si absent
  - lance les prédictions
  - demande des corrections (`yes/no`)
  - réentraîne le modèle avec les corrections

---

## Conseils pour GitHub

- Ajouter un `.gitignore` pour éviter de versionner les environnements virtuels (`ia-env/`, `.venv/`) et caches Python.
- Les fichiers modèle (`*.keras`) peuvent être volumineux : envisager Git LFS si nécessaire.

---

## Dépannage rapide

- **`Aucune image test*.png trouvée dans dataset.`**
  - Vérifier que des fichiers `test1.png`, `test2.png`, etc. sont bien dans `dataset/`.

- **Erreur d'import TensorFlow/OpenCV**
  - Vérifier que l'environnement virtuel est activé.
  - Réinstaller les dépendances avec `pip install tensorflow opencv-python numpy pillow`.
