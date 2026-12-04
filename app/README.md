# Lancer l’application

L’application utilise le modèle et le vocabulaire enregistrés dans `artifacts/`.

## Sur l’ordinateur

1. Installez les dépendances : `pip install -r requirements-app.txt`.
2. Lancez : `streamlit run app/app.py`.
3. Ouvrez l’adresse affichée dans le terminal.

## Avec Docker

Créez l’image depuis le dossier du projet : `docker build -t ag-news-app .`

Lancez l’application : `docker run --rm -p 8501:8501 ag-news-app`

Le navigateur ouvre l’application à l’adresse `http://localhost:8501`.
