from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

# Load your model and vectorizer
model = joblib.load('customer_feedback_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

@app.route('/')
def home():
    return render_template('index.html')  # serves your HTML

# Add your /predict API here (POST method) for sentiment prediction
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    feedbacks = data.get('feedbacks', [])
    if not feedbacks:
        return jsonify({'error': 'No feedbacks provided'}), 400

    # Preprocess feedbacks if needed
    processed = [f.lower() for f in feedbacks]

    # Transform and predict
    feedback_vec = vectorizer.transform(processed)
    preds = model.predict(feedback_vec)

    # Generate replies based on sentiment
    def generate_reply(sentiment):
        if sentiment == 'positive':
            return "Thank you for your positive feedback!"
        elif sentiment == 'negative':
            return "We're sorry to hear that. We'll improve."
        else:
            return "Thank you for your feedback."

    results = []
    for fb, sentiment in zip(feedbacks, preds):
        reply = generate_reply(sentiment)
        results.append({
            'feedback': fb,
            'predicted_sentiment': sentiment,
            'generated_reply': reply
        })

    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True)

