"""import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from nltk.util import pr
import re

import nltk

nltk.download('stopwords')

import re
import nltk
from nltk.util import pr
stemmer = nltk.SnowballStemmer("english")
from nltk.corpus import stopwords
import string
stopword = set(stopwords.words("english"))

df = pd.read_csv("twitter_data.csv")
print(df.head())

df["labels"] = df["class"].map({0:"Hate Speech Detected", 1:"Offensive Language Detected", 3:"No Hate speech and offensive speech detected"})
print(df.head())

df = df[["tweet", "labels"]]
df.head()

def clean(text):
  text = str(text).lower()
  text = re.sub(r'\[.*?\]', '', text)
  text = re.sub(r'https?://\S+|www\.\S+', '', text)
  text = re.sub(r'<.*?>', '', text)
  text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
  text = re.sub(r'\n', ' ', text)
  text = re.sub(r'\w*\d\w*', '', text)
  text = [word for word in text.split(' ') if word not in stopword]
  text = " ".join(text)
  return text
df['tweet'] = df["tweet"].apply(clean)
print(df['tweet'])

df.head()

df['labels'] = df['labels'].fillna("No Hate and Offensive speech")

x = np.array(df['tweet'])
y = np.array(df["labels"])

cv = CountVectorizer()
x = cv.fit_transform(x)
X_train, X_test,y_train,y_test = train_test_split(x,y,test_size = 0.33,random_state = 42)
clf = DecisionTreeClassifier()
clf.fit(X_train,y_train)

def detect(text):
  test_data = text
  df = cv.transform([test_data]).toarray()
  print(clf.predict(df))

n= 1
while(n):
  print("Write 'exit' to close the code")
  text = input("Enter your message: ")
  if(text =="exit"):
    break
  else:
    detect(text)"""

from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import re, string
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load stopwords
nltk.download('stopwords')
from nltk.corpus import stopwords
stopword = set(stopwords.words("english"))

# Load dataset
df = pd.read_csv("twitter_data.csv")
df["labels"] = df["class"].map({0:"Hate Speech Detected", 
                                1:"Offensive Language Detected", 
                                3:"No Hate speech and offensive speech detected"})
df = df[["tweet", "labels"]]

# Clean function
def clean(text):
    text = str(text).lower()
    text = re.sub(r'\\[.*?\\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = [word for word in text.split(' ') if word not in stopword]
    text = " ".join(text)
    return text

df['tweet'] = df["tweet"].apply(clean)
df['labels'] = df['labels'].fillna("No Hate and Offensive speech")

# Training
x = np.array(df['tweet'])
y = np.array(df["labels"])
cv = CountVectorizer()
x = cv.fit_transform(x)
X_train, X_test,y_train,y_test = train_test_split(x,y,test_size = 0.33,random_state = 42)
clf = DecisionTreeClassifier()
clf.fit(X_train,y_train)

# Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")   # frontend page

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    message = data['message']
    vec = cv.transform([message]).toarray()
    prediction = clf.predict(vec)[0]
    return jsonify({"prediction": prediction})

if __name__ == '__main__':
    app.run(debug=True)
