import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn import preprocessing
import matplotlib.pyplot as plt
import io
import math
import html
import re
import simplemma
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def extract_overviews(file_path="movies.csv"):
    """Citeste fisierul CSV si returneaza titlurile (title), descrierile (overview) si scorul popularity."""
    df = pd.read_csv(file_path)
    titles = df["title"].fillna("").astype(str).tolist()
    overviews = df["overview"].fillna("").astype(str).tolist()
    popularities = df["popularity"].fillna(0.0).astype(float).tolist()
    return titles, overviews, popularities


def lemmatize_word(word):
    return simplemma.lemmatize(word, lang="en").lower()


def preprocess_text(text):
    if not isinstance(text, str) or not text.strip():
        return ""

    text = re.sub(r"<[^>]+>", " ", html.unescape(text))
    text = re.sub(r"[^a-z\s]", " ", text.lower())

    tokens = []
    for word in text.split():
        if len(word) > 2 and word not in ENGLISH_STOP_WORDS:
            lemma = lemmatize_word(word)
            if len(lemma) > 2 and lemma not in ENGLISH_STOP_WORDS:
                tokens.append(lemma)

    return " ".join(tokens)


titles, overviews, popularities = extract_overviews("movies.csv")

top_indices = np.argsort(popularities)[::-1][:1000]
selected_titles = [titles[i] for i in top_indices]
selected_overviews = [overviews[i] for i in top_indices]

#Apply preprocessing
preprocessed_overviews = [preprocess_text(desc) for desc in selected_overviews]

tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(preprocessed_overviews)

#Show feature words
feature_names = tfidf.get_feature_names_out()
print(feature_names)

#Show vocabulary and its lenght
print(len(tfidf.vocabulary_))
print(tfidf.vocabulary_)

#Calculate cosine similarity matrix
similarity_matrix = cosine_similarity(tfidf_matrix)
print(similarity_matrix)

#Select and display the most similar movie pairs
pairs = []
n_movies = len(selected_titles)
for i in range(n_movies):
    for j in range(i + 1, n_movies):
        pairs.append((similarity_matrix[i][j], selected_titles[i], selected_titles[j]))

pairs.sort(key=lambda x: x[0], reverse=True)

print("\nMost similar movie pair:")
for score, movie_1, movie_2 in pairs[:1]:
    print(f"{movie_1}  <-->  {movie_2}: {score:.4f}")




