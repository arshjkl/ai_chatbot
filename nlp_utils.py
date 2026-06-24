import nltk
nltk.download
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmetizer = WordNetLemmatizer()

def preprocess(text):
    tokens = word_tokenize(text.lower())
    cleaned =   [lemmetizer.lemmatize(word) for word in tokens if word.isalnum() and word not in stop_words]
    return cleaned
     
vectorizer = TfidfVectorizer(tokenizer=preprocess)
def vectorize(corpus):
    vectors = vectorizer.fit_transform(corpus)
    return vectors
 
