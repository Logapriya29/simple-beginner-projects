# simple-beginner-projects
Tweet Sentiment Analysis Dashboard

This project is a Streamlit-based web application that allows users to analyze the sentiment of tweets in real-time. It uses Natural Language Processing (NLP) techniques and a Logistic Regression model to classify tweets as positive, negative, or neutral.

Features

1.Tweet Input & Sentiment Prediction
   * Users can enter any tweet in the text area.
   * on clicking the "Analyze Sentiment" button, the app predicts the sentiment of the tweet.
2.Dataset Cleaning & Preprocessing
   * Tweets are cleaned to remove mentions, hashtags, URLs, special characters, and stopwords.
   * Text is converted to lowercase for consistent processing.
3.Model Training
   * The app uses a TF-IDF vectorizer to convert tweets into numerical features.
   * A Logistic Regression model is trained on a dataset of tweets with labeled sentiments.
   * Dataset is split into training (80%) and testing (20%) sets.
4.Visualization
   * Displays a bar chart showing the distribution of sentiments (positive, negative, neutral) in the dataset.

Installation & Usage

 * Clone the repository:

git clone <repository_url>
cd <repository_folder>

* Install dependencies:

pip install -r requirements.txt

* Place your dataset tweets.csv in the root folder.
The CSV file must contain at least two columns:

tweet → the text of the tweet
sentiment → sentiment label (positive, negative, neutral)

* Run the app with Streamlit:

streamlit run tweet_sentiment_app.py

* Open the URL provided by Streamlit in your browser and start analyzing tweets.

Dependencies:

1.pandas – for data manipulation
2.re – for regex-based text cleaning
3.nltk – for natural language processing and stopwords
4.scikit-learn – for TF-IDF vectorization and Logistic Regression
5.matplotlib – for plotting sentiment distribution
6.streamlit – for interactive web application

How it Works:

1.The tweet entered by the user is cleaned to remove noise.
2.The cleaned text is transformed into a TF-IDF feature vector.
3.The Logistic Regression model predicts the sentiment.
4.The predicted sentiment is displayed, and users can see the overall sentiment distribution of the dataset in a bar chart.

Future Improvements:

* Add support for emoji and slang detection.
* Integrate real-time Twitter API streaming for live sentiment analysis.
* Use more advanced NLP models like LSTM, BERT, or RoBERTa for improved accuracy.
