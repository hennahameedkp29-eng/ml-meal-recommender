from flask import Flask, render_template, request
from recommender import get_recommendations

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        calories = float(request.form['calories'])
        protein = float(request.form['protein'])
        time_available = int(request.form['time_available'])
        diet_type = request.form['diet_type']
        allergens = request.form['allergens'].split(',') if request.form['allergens'] else []
        ingredient_pref = request.form['ingredient_pref'].split(',') if request.form['ingredient_pref'] else []

        results = get_recommendations(calories, protein, time_available, diet_type, allergens, ingredient_pref)
        return render_template('results.html', recipes=results)

    except Exception as e:
        return f"<h3>Error: {e}</h3>"

if __name__ == '__main__':
    app.run(debug=True)
