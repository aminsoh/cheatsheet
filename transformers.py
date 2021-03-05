# ##### HuggingFace Transformers #####

from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

# # Load model
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = AutoModelForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# # Tokenize
inputs = tokenizer(
    "Hello world",
    padding='max_length',
    truncation=True,
    max_length=128,
    return_tensors='pt'
)

# ##### Trainer API #####

from transformers import Trainer, TrainingArguments
from datasets import load_dataset

training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    warmup_steps=500,
    weight_decay=0.01,
    evaluation_strategy='epoch',
    fp16=True,
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=load_dataset('imdb')['train'],
    eval_dataset=load_dataset('imdb')['test'],
)
trainer.train()

# ##### Pipeline API #####

from transformers import pipeline

classifier = pipeline('sentiment-analysis')
generator  = pipeline('text-generation', model='gpt2')
ner        = pipeline('ner', grouped_entities=True)
qa         = pipeline('question-answering')
zsc        = pipeline('zero-shot-classification')

result = zsc("This is a sports article", candidate_labels=["sports", "politics", "science"])
