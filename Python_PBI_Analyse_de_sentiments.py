import nltk
nltk.download('vader_lexicon')

# Load the necessary dependencies
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Load the sentiment analyzer
sia = SentimentIntensityAnalyzer()

#Apply the analyzer over each comment in the 'Message' column
#and create a new column 'polarity_scores' with the sentiment score
dataset['polarity_scores'] = dataset['Message'].apply(lambda x: sia.polarity_scores(x)['compound'])

# Output the dataset with the sentiment score column added
output = dataset
