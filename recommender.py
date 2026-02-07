import pandas as pd
import numpy as np
import ast
import re
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import fuzz

df = pd.read_csv('recipes_with_diet_type.csv')

def parse_nutrition(nutrition_str):
    try:
        nutrition = ast.literal_eval(nutrition_str)
        return nutrition + [0] * (7 - len(nutrition)) if len(nutrition) < 7 else nutrition
    except:
        return [0] * 7

df['nutrition'] = df['nutrition'].apply(parse_nutrition)
df['calories'] = df['nutrition'].apply(lambda x: x[0])
df['protein'] = df['nutrition'].apply(lambda x: x[4])
df['minutes'] = df['minutes'].astype(float)

def clean_ingredients(ingredients):
    if isinstance(ingredients, str):
        ingredients = re.sub(r"[\[\]']", '', ingredients)
        ingredients = ingredients.replace(',', ' ')
        ingredients = re.sub(r'\s+', ' ', ingredients)
        return ingredients.strip().lower()
    return ''

df['ingredient_text'] = df['ingredients'].apply(clean_ingredients)
df['diet_type'] = df['diet_type'].astype(str).str.lower()
for tag in ['non_vegetarian', 'vegetarian']:
    if tag not in df['diet_type'].unique():
        dummy = df.iloc[0].copy()
        dummy['diet_type'] = tag
        df = pd.concat([df, pd.DataFrame([dummy])], ignore_index=True)

df = df[['calories', 'protein', 'minutes', 'diet_type', 'name', 'ingredients', 'steps', 'ingredient_text']]

column_transformer = ColumnTransformer(transformers=[
    ('num', StandardScaler(), ['calories', 'protein', 'minutes']),
    ('cat', OneHotEncoder(handle_unknown='ignore'), ['diet_type'])
])
column_transformer.fit(df)

tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(df['ingredient_text'])

def parse_ingredients(ingredients):
    try:
        parsed = ast.literal_eval(ingredients) if isinstance(ingredients, str) else ingredients
        return [i.strip() for i in parsed if isinstance(i, str) and i.strip()]
    except:
        return []

def parse_steps(steps):
    try:
        parsed = ast.literal_eval(steps) if isinstance(steps, str) else steps
        return [s.strip() for s in parsed if isinstance(s, str) and s.strip()]
    except:
        return []

def get_recommendations(calories, protein, time_available, diet_type, allergens, ingredient_pref):
    df_filtered = df[df['minutes'] <= time_available].copy()

    # Filter allergens
    if allergens:
        allergen_list = [a.strip().lower() for a in allergens]
        def has_allergen(ingredient_list):
            ingredients = parse_ingredients(ingredient_list)
            return any(fuzz.partial_ratio(a.lower(), ing.lower()) > 80 for ing in ingredients for a in allergen_list)
        df_filtered = df_filtered[~df_filtered['ingredients'].apply(has_allergen)]

    # Diet type
    df_filtered = df_filtered[df_filtered['diet_type'].str.lower() == diet_type.lower()].reset_index(drop=True)
    if df_filtered.empty:
        return []

    # Protein
    df_filtered = df_filtered[df_filtered['protein'] >= protein - 10]
    if df_filtered.empty:
        return []

    user_input = pd.DataFrame([{
        'calories': calories,
        'protein': protein,
        'minutes': time_available,
        'diet_type': diet_type.lower()
    }])
    X_user = column_transformer.transform(user_input)
    X_filtered = column_transformer.transform(df_filtered[['calories', 'protein', 'minutes', 'diet_type']])
    n_neighbors = min(10, len(df_filtered))
    knn = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean')
    knn.fit(X_filtered)
    distances, indices = knn.kneighbors(X_user, n_neighbors=n_neighbors)
    top_knn = df_filtered.iloc[indices[0]].copy()

    if ingredient_pref:
        tfidf_input = tfidf_vectorizer.transform([' '.join(ingredient_pref)])
        tfidf_knn = tfidf_vectorizer.transform(top_knn['ingredient_text'])
        sims = cosine_similarity(tfidf_input, tfidf_knn).flatten()
        top_knn['sim_score'] = sims
        top_knn = top_knn.sort_values(by='sim_score', ascending=False).head(3)
    else:
        top_knn = top_knn.head(3)

    results = []
    for _, row in top_knn.iterrows():
        results.append({
            "name": row['name'],
            "minutes": row['minutes'],
            "calories": row['calories'],
            "protein": row['protein'],
            "ingredients": parse_ingredients(row['ingredients']),
            "steps": parse_steps(row['steps'])
        })

    return results