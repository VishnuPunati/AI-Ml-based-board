import nltk 
from nltk.corpus import words, stopwords, cmudict, reuters
from spellchecker import SpellChecker
from transformers import pipeline
from nltk import FreqDist
import Levenshtein

# Download NLTK data
nltk.download('words')
nltk.download('stopwords')
nltk.download('cmudict')
nltk.download('reuters')
nltk.download('punkt')
nltk.download('words', download_dir='C:/nltk_data')
nltk.download('stopwords', download_dir='C:/nltk_data')
nltk.download('cmudict', download_dir='C:/nltk_data')
nltk.download('reuters', download_dir='C:/nltk_data')
nltk.download('punkt', download_dir='C:/nltk_data')


# Load essential NLTK resources
dictionary = set(words.words())
stop_words = set(stopwords.words('english'))
cmu_dict = cmudict.dict()
reuters_words = set(reuters.words())
freq_dist = FreqDist(reuters.words())

# Initialize tools
spell = SpellChecker()
corrector = pipeline("fill-mask", model="bert-base-uncased")

# Helper Functions
def is_stopword(word):
    return word.lower() in stop_words

def symspell_autocorrect(word):
    return spell.correction(word) or word

def levenshtein_autocorrect(word, word_list):
    suggestions = sorted(word_list, key=lambda w: Levenshtein.distance(word.lower(), w.lower()))
    return suggestions[0] if suggestions else word

def get_phonetic_correction(word):
    return word if word in cmu_dict else word

def bert_contextual_correction(text):
    words = text.split()
    corrected_words = []
    for i, word in enumerate(words):
        if word.lower() not in dictionary:
            masked_text = " ".join(words[:i] + ["[MASK]"] + words[i+1:])
            try:
                predictions = corrector(masked_text)
                best_suggestion = max(
                    (p for p in predictions if p['token_str'].lower() in dictionary),
                    key=lambda p: p['score'],
                    default=None
                )
                corrected_words.append(best_suggestion['token_str'] if best_suggestion else word)
            except Exception as e:
                print(f"BERT correction failed: {e}")
                corrected_words.append(word)
        else:
            corrected_words.append(word)
    return ' '.join(corrected_words)

def robust_autocorrect(text):
    words = text.split()
    corrected_words = []
    for word in words:
        if is_stopword(word):
            corrected_words.append(word)
            continue
        corrected = symspell_autocorrect(word)
        if corrected.lower() not in dictionary:
            corrected = get_phonetic_correction(corrected)
        if corrected.lower() not in dictionary:
            corrected = levenshtein_autocorrect(corrected, dictionary)
        if corrected.lower() not in freq_dist:
            corrected = levenshtein_autocorrect(corrected, reuters_words)
        if corrected.lower() not in dictionary:
            context_text = ' '.join(corrected_words + [word] + words[len(corrected_words)+1:])
            corrected_context = bert_contextual_correction(context_text)
            corrected_words.append(corrected_context.split()[len(corrected_words)])
        else:
            corrected_words.append(corrected)
    return ' '.join(corrected_words)
