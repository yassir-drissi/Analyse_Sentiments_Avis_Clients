# Projet Data Mining: Analyse de Sentiments des Avis Clients

## 1. Contexte du projet
Ce projet a pour objectif de construire une chaîne complète d'analyse de sentiments appliquée à des avis clients Amazon.  
Le travail couvre les étapes classiques du text mining:
- préparation des données
- nettoyage linguistique
- vectorisation des textes
- entraînement de modèles de classification
- comparaison des performances
- visualisation des résultats

Le notebook principal est:
- `Analyse_Sentiments_Avis_ClientsDRISSI_Yassir.ipynb`

Le dataset principal est:
- `Reviews.csv`

---

## 2. Objectifs du projet
Les objectifs techniques et analytiques sont:
- Transformer les notes utilisateurs en classes de sentiment binaire (positif/négatif)
- Nettoyer et normaliser les textes pour réduire le bruit
- Représenter les avis avec deux approches (BoW et TF-IDF)
- Évaluer des modèles classiques de Machine Learning
- Tester une approche contextuelle basée sur BERT
- Interpréter les résultats avec des visualisations explicites

---

## 3. Dataset utilisé
- **Source**: Kaggle - *Amazon Fine Food Reviews*
- **Accès**: via `kagglehub`
- **Taille d'origine (dataset Kaggle)**: environ 500 000 avis
- **Taille utilisée dans le notebook**: échantillon de 20 000 lignes

### Colonnes exploitées
- `Score`: note utilisateur (1 à 5)
- `Text`: contenu textuel complet de l'avis
- `Summary`: résumé court de l'avis

### Construction de la cible (label)
Le projet convertit le score en sentiment binaire:
- `Score > 3` -> `sentiment = 1` (positif)
- `Score < 3` -> `sentiment = 0` (négatif)
- `Score == 3` est supprimé (avis neutres retirés)

Cette stratégie simplifie la tâche de classification en évitant l'ambiguïté des avis neutres.

---

## 4. Bibliothèques et outils utilisés

### 4.1 Manipulation de données
- `pandas`
- `numpy`
- `os`

### 4.2 Téléchargement du dataset
- `kagglehub`

### 4.3 NLP et prétraitement
- `re`
- `nltk`
  - `stopwords`
  - `word_tokenize`
  - `WordNetLemmatizer`

### 4.4 Représentation vectorielle
- `sklearn.feature_extraction.text.CountVectorizer` (BoW)
- `sklearn.feature_extraction.text.TfidfVectorizer` (TF-IDF)

### 4.5 Modélisation et évaluation
- `sklearn.model_selection.train_test_split`
- `sklearn.linear_model.LogisticRegression`
- `sklearn.naive_bayes.MultinomialNB`
- `sklearn.metrics`
  - `classification_report`
  - `confusion_matrix`

### 4.6 Modèle contextuel avancé
- `transformers` (pipeline de sentiment)
- `torch`
- `tqdm`

### 4.7 Visualisation
- `matplotlib`
- `seaborn`
- `wordcloud`

---

## 5. Pipeline méthodologique

### Étape A - Chargement et exploration initiale
- Chargement d'un sous-ensemble de 20 000 avis
- Vérification rapide des colonnes, valeurs manquantes et dimensions
- Analyse de la répartition des classes de sentiment
- Calcul de la longueur moyenne des avis

### Étape B - Prétraitement du texte
Le nettoyage appliqué inclut:
- conversion en minuscules
- suppression des caractères non alphabétiques
- tokenisation
- suppression des stopwords
- lemmatisation

Point important: la négation (`not`, `no`, `never`, etc.) est volontairement conservée pour éviter de perdre l'inversion du sentiment.

### Étape C - Représentation BoW
- Construction d'une matrice document-terme
- Limitation du vocabulaire aux 5000 mots les plus fréquents
- Extraction des mots les plus fréquents du corpus

### Étape D - Représentation TF-IDF
- Construction d'une matrice TF-IDF (5000 features)
- Analyse des mots les plus discriminants via le score IDF

### Étape E - Classification classique
- Division des données: 80% entraînement / 20% test
- Modèles entraînés:
  - Régression Logistique
  - Naive Bayes multinomial
- Évaluation via précision globale et métriques par classe

### Étape F - Analyse contextuelle avec BERT
- Modèle utilisé: `distilbert-base-uncased-finetuned-sst-2-english`
- Test sur un échantillon de 1000 avis
- Conversion des prédictions `POSITIVE/NEGATIVE` vers `1/0`
- Comparaison qualitative avec les modèles classiques

### Étape H - Visualisations
- Matrice de confusion (Régression Logistique)
- Nuage de mots des avis positifs
- Nuage de mots des avis négatifs

---

## 6. Analyse des résultats obtenus

### 6.1 Résultats des modèles classiques
Le notebook produit un `classification_report` complet pour:
- Régression Logistique
- Naive Bayes

Les métriques affichées incluent:
- `precision`
- `recall`
- `f1-score`
- `support`

Interprétation générale attendue:
- La **Régression Logistique** est souvent plus robuste en TF-IDF sur des textes d'avis
- **Naive Bayes** reste une excellente baseline, rapide à entraîner

### 6.2 Résultats de BERT
Le modèle DistilBERT apporte une compréhension contextuelle plus riche qu'un simple sac de mots, en particulier sur:
- formulations ambiguës
- dépendances contextuelles
- structures de phrase plus complexes

Attention: le coût de calcul est plus élevé (latence CPU plus grande) par rapport aux modèles classiques.

### 6.3 Lecture métier
Le pipeline permet de:
- détecter automatiquement la polarité des avis
- extraire les thèmes récurrents de satisfaction/insatisfaction
- poser les bases d'un système de monitoring de l'expérience client

---

## 7. Visualisations reçues et interprétation

### 7.1 Matrice de confusion
La matrice de confusion montre:
- vrais positifs / vrais négatifs
- faux positifs / faux négatifs

Elle permet de diagnostiquer:
- le type d'erreurs dominant
- l'équilibre du modèle entre classes positives et négatives

### 7.2 WordCloud des avis positifs
Le nuage de mots positif fait ressortir:
- les termes associés à la satisfaction
- les mots fréquents dans les retours favorables

### 7.3 WordCloud des avis négatifs
Le nuage de mots négatif met en évidence:
- les termes de plainte ou d'insatisfaction
- les signaux linguistiques liés aux expériences négatives

### 7.4 Captures disponibles
Les captures du rapport se trouvent dans:
- `Captures_rapport/`
  - `Dataset.PNG`
  - `installation.PNG`

---

## 8. Structure du projet

```text
Projet/
├─ Analyse_Sentiments_Avis_ClientsDRISSI_Yassir.ipynb
├─ Reviews.csv
├─ Projet_text_mining.pdf
└─ Captures_rapport/
   ├─ Dataset.PNG
   └─ installation.PNG
```

---

## 9. Installation et exécution

### 9.1 Prérequis
- Python 3.10+
- Jupyter Notebook ou VS Code avec extension Jupyter

### 9.2 Installation rapide
```bash
pip install kagglehub pandas numpy nltk scikit-learn matplotlib seaborn wordcloud transformers torch tqdm
```

### 9.3 Ressources NLTK à télécharger
Le notebook télécharge automatiquement:
- `punkt`
- `punkt_tab`
- `stopwords`
- `wordnet`

### 9.4 Exécution
1. Ouvrir le notebook `Analyse_Sentiments_Avis_ClientsDRISSI_Yassir.ipynb`
2. Exécuter les cellules dans l'ordre
3. Vérifier les rapports de classification et les figures générées

---

## 10. Limites du travail
- Échantillonnage à 20 000 lignes (et non dataset complet)
- Suppression de la classe neutre (score 3)
- BERT évalué sur un sous-ensemble (1000 avis)
- Pas d'optimisation avancée des hyperparamètres

---

## 11. Pistes d'amélioration
- Effectuer une validation croisée
- Tester d'autres modèles (SVM linéaire, XGBoost texte)
- Faire une recherche d'hyperparamètres (GridSearch/RandomSearch)
- Ajouter des visualisations temporelles ou par produit
- Étendre l'analyse à une classification multi-classes (1..5)
- Sauvegarder le meilleur modèle pour déploiement API

---

## 12. Conclusion
Ce projet démontre une démarche complète de text mining appliquée à l'analyse de sentiments, depuis la préparation des données jusqu'à l'interprétation visuelle des résultats.  
La comparaison entre approches classiques (TF-IDF + modèles linéaires/probabilistes) et approche contextuelle (BERT) offre une base solide pour des travaux plus avancés en NLP orienté expérience client.
