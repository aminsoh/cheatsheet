# ##### NLP Preprocessing #####

import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ##### spaCy #####

import spacy
nlp = spacy.load('en_core_web_sm')
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")
for ent in doc.ents:
    print(ent.text, ent.label_)
for sent in doc.sents:
    print(sent.text)

# ##### SentencePiece #####

import sentencepiece as spm
spm.SentencePieceTrainer.train(
    input='corpus.txt', model_prefix='tok', vocab_size=32000, model_type='bpe'
)
sp = spm.SentencePieceProcessor(model_file='tok.model')
ids = sp.encode("Hello world", out_type=int)
decoded = sp.decode(ids)

# ##### HuggingFace datasets #####

from datasets import load_dataset
dataset = load_dataset('glue', 'sst2')
dataset = load_dataset('squad')
