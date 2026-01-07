 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
import joblib
import random
import os
import json
from PIL import Image
import tensorflow as tf
import cv2
import numpy as np

# Database setup
from flask import Flask, request, jsonify, render_template, redirect, url_for, flash, session
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_sqlalchemy import SQLAlchemy
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField, TextAreaField, IntegerField
from wtforms.validators import DataRequired, Email, Length, EqualTo
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///ecommerce.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Cart(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    product_id = db.Column(db.Integer, nullable=False)
    quantity = db.Column(db.Integer, default=1)

class Order(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    total = db.Column(db.Float, nullable=False)
    items = db.Column(db.Text, nullable=False)  # JSON string of items

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Forms
class RegistrationForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired(), Length(min=2, max=150)])
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired(), Length(min=6)])
    confirm_password = PasswordField('Confirm Password', validators=[DataRequired(), EqualTo('password')])
    submit = SubmitField('Register')

class LoginForm(FlaskForm):
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired()])
    submit = SubmitField('Login')

class ReviewForm(FlaskForm):
    review_text = TextAreaField('Review', validators=[DataRequired()])
    submit = SubmitField('Submit Review')

# Step 1: Load the dataset (Assuming CSV format)
# Replace with the correct path to your CSV file
import pandas as pd; 
df = pd.read_csv('feedback.csv', encoding='latin1');
df.columns = df.columns.str.strip().str.lower()

# Check for missing values
print(df.isnull().sum())

# Step 2: Preprocessing (simple text cleaning)
# Drop rows with missing values
df.dropna(subset=['feedback', 'sentiment'], inplace=True)

# Simple text preprocessing (lowercase, remove stopwords)
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    # Lowercase the text
    text = text.lower()
    # Remove stopwords
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

df['cleaned_feedback'] = df['feedback'].apply(preprocess_text)

# Step 3: Split the data into features and labels
X = df['cleaned_feedback']  # Features (customer feedback text)
y = df['sentiment']  # Labels (positive/negative/neutral sentiments)

# Convert text into numerical features using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X).toarray()

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train the model (Random Forest in this case)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 6: Predict and evaluate the model
y_pred = model.predict(X_test)

# Evaluate model accuracy and print the classification report
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("Confusion Matrix: \n", confusion_matrix(y_test, y_pred))
print("Classification Report: \n", classification_report(y_test, y_pred))

# Load products data
products_df = pd.read_csv('products.csv')

# Load or train models
try:
    model = joblib.load('customer_feedback_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    print("Loaded saved model and vectorizer.")
except FileNotFoundError:
    # Train if not exist
    # Step 5: Train the model (Random Forest in this case)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Step 6: Predict and evaluate the model
    y_pred = model.predict(X_test)

    # Evaluate model accuracy and print the classification report
    print("Accuracy: ", accuracy_score(y_test, y_pred))
    print("Confusion Matrix: \n", confusion_matrix(y_test, y_pred))
    print("Classification Report: \n", classification_report(y_test, y_pred))

    # Save the trained model using joblib
    joblib.dump(model, 'customer_feedback_model.pkl')
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    print("Trained and saved model and vectorizer.")

# Simple TensorFlow model for image classification (good/damaged)
# For simplicity, assume a pre-trained model or basic CNN
# In real scenario, train on dataset of good/damaged product images
def classify_image(image_path):
    # Placeholder: Load image and classify
    # Here, we'll use a simple heuristic or pre-trained model
    # For demo, randomly classify as 'good' or 'damaged'
    # Replace with actual TensorFlow model
    img = cv2.imread(image_path)
    if img is None:
        return 'unknown'
    # Simple check: if image has high brightness, assume good
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(gray)
    if avg_brightness > 128:
        return 'good'
    else:
        return 'damaged'

def generate_reply(sentiment):
    if sentiment == 'Positive':
        return "Thank you for your positive feedback! We're glad you liked it."
    elif sentiment == 'Negative':
        return "We're sorry to hear about your experience. We'll work to improve."
    else:
        return "Thank you for your feedback."

def recommend_products(sentiment):
    if sentiment == 'Positive':
        # Recommend similar or premium products
        recs = products_df.sample(2).to_dict('records')
        return f"Based on your positive feedback, you might like these products: {', '.join([f'{p['name']} (${p['price']})' for p in recs])}"
    elif sentiment == 'Negative':
        # Recommend alternatives or discounts
        recs = products_df.sample(2).to_dict('records')
        return f"We're sorry. As compensation, check out these alternatives: {', '.join([f'{p['name']} (${p['price']})' for p in recs])}"
    else:
        # Neutral: general recommendations
        recs = products_df.sample(2).to_dict('records')
        return f"Thank you. Here are some popular products: {', '.join([f'{p['name']} (${p['price']})' for p in recs])}"

@app.route('/')
def home():
    prods = products_df.to_dict('records')
    return render_template('index.html', products=prods)
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    feedbacks = data.get('feedbacks', [])
    if not feedbacks:
        return jsonify({'error': 'No feedbacks provided'}), 400

    # Preprocess feedbacks
    preprocessed_feedbacks = [preprocess_text(fb) for fb in feedbacks]

    # Transform and predict
    feedback_vec = vectorizer.transform(preprocessed_feedbacks)
    preds = model.predict(feedback_vec)

    results = []
    for fb, sentiment in zip(feedbacks, preds):
        reply = generate_reply(sentiment)
        rec = recommend_products(sentiment)
        results.append({
            'feedback': fb,
            'predicted_sentiment': sentiment,
            'generated_reply': reply,
            'recommendation': rec
        })

    return jsonify(results)

@app.route('/register', methods=['GET', 'POST'])
def register():
    form = RegistrationForm()
    if form.validate_on_submit():
        user = User(username=form.username.data, email=form.email.data)
        user.set_password(form.password.data)
        db.session.add(user)
        db.session.commit()
        flash('Registration successful! Please log in.')
        return redirect(url_for('login'))
    return render_template('register.html', form=form)

@app.route('/login', methods=['GET', 'POST'])
def login():
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data).first()
        if user and user.check_password(form.password.data):
            login_user(user)
            return redirect(url_for('home'))
        flash('Invalid email or password.')
    return render_template('login.html', form=form)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

@app.route('/products')
def products():
    category = request.args.get('category')
    if category:
        prods = products_df[products_df['category'] == category].to_dict('records')
    else:
        prods = products_df.to_dict('records')
    return render_template('products.html', products=prods)

@app.route('/product/<int:product_id>', methods=['GET', 'POST'])
def product_detail(product_id):
    prod = products_df.iloc[product_id - 1].to_dict()  # Assuming index starts from 0
    form = ReviewForm()
    if form.validate_on_submit() and current_user.is_authenticated:
        # Analyze sentiment of review
        review_text = form.review_text.data
        preprocessed = preprocess_text(review_text)
        vec = vectorizer.transform([preprocessed])
        sentiment = model.predict(vec)[0]
        # In real app, save review to database
        flash(f'Review submitted! Sentiment: {sentiment}')
        return redirect(url_for('product_detail', product_id=product_id))
    return render_template('product_detail.html', product=prod, form=form)

@app.route('/cart')
@login_required
def cart():
    cart_items = Cart.query.filter_by(user_id=current_user.id).all()
    items = []
    total = 0
    for item in cart_items:
        prod = products_df.iloc[item.product_id - 1]
        items.append({'name': prod['name'], 'price': prod['price'], 'quantity': item.quantity})
        total += prod['price'] * item.quantity
    return render_template('cart.html', items=items, total=total)

@app.route('/add_to_cart/<int:product_id>')
@login_required
def add_to_cart(product_id):
    cart_item = Cart.query.filter_by(user_id=current_user.id, product_id=product_id).first()
    if cart_item:
        cart_item.quantity += 1
    else:
        cart_item = Cart(user_id=current_user.id, product_id=product_id)
        db.session.add(cart_item)
    db.session.commit()
    flash('Added to cart!')
    return redirect(url_for('products'))

@app.route('/checkout', methods=['GET', 'POST'])
@login_required
def checkout():
    cart_items = Cart.query.filter_by(user_id=current_user.id).all()
    if not cart_items:
        flash('Your cart is empty.')
        return redirect(url_for('cart'))
    items = []
    total = 0
    for item in cart_items:
        prod = products_df.iloc[item.product_id - 1]
        items.append({'id': item.product_id, 'name': prod['name'], 'price': prod['price'], 'quantity': item.quantity})
        total += prod['price'] * item.quantity
    if request.method == 'POST':
        # Simulate payment
        order = Order(user_id=current_user.id, total=total, items=json.dumps(items))
        db.session.add(order)
        Cart.query.filter_by(user_id=current_user.id).delete()
        db.session.commit()
        flash('Order placed successfully!')
        return redirect(url_for('profile'))
    return render_template('checkout.html', items=items, total=total)

@app.route('/profile')
@login_required
def profile():
    orders = Order.query.filter_by(user_id=current_user.id).all()
    return render_template('profile.html', orders=orders)

@app.route('/chat', methods=['POST'])
def chat():
    message = request.form.get('message', '').strip()
    file = request.files.get('image')
    response_text = ""

    if message:
        # Preprocess the message
        preprocessed_message = preprocess_text(message)

        # Analyze sentiment of the message
        msg_vec = vectorizer.transform([preprocessed_message])
        sentiment = model.predict(msg_vec)[0]

        # Generate reply and recommendation
        reply = generate_reply(sentiment)
        rec = recommend_products(sentiment)
        response_text = f"{reply} {rec}"

    if file:
        filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filename)
        condition = classify_image(filename)
        if condition == 'good':
            response_text += " Your image looks good! Thanks for sharing."
        elif condition == 'damaged':
            response_text += " Your image appears damaged. We recommend checking our return policy."
        else:
            response_text += " Unable to classify the image."

    return jsonify({'reply': response_text})

# Test predictions on sample feedback
sample_feedbacks = ["Great product!", "It crashed on startup", "Average experience"]
sample_vec = vectorizer.transform(sample_feedbacks)
sample_preds = model.predict(sample_vec)

print("\nSample Predictions:")
for fb, pred in zip(sample_feedbacks, sample_preds):
    reply = generate_reply(pred)
    print(f"Feedback: {fb}")
    print(f"Predicted Sentiment: {pred}")
    print(f"Generated Reply: {reply}")
    print("-" * 50)

# === RUN THE APP ===
if __name__ == '__main__':
    with app.app_context():
        db.create_all()  # Create tables
    import threading
    import time
    import webbrowser

    def open_browser():
        time.sleep(2)  # Wait for server to start
        webbrowser.open('http://localhost:5000')

    threading.Thread(target=open_browser).start()
    app.run(debug=True)
