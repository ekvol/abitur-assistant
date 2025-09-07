# -*- coding: utf-8 -*-
import pandas as pd
import re
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# ---------------------------
# 1. Загрузка данных
# ---------------------------
data = pd.read_csv("questions_4360.csv")  # CSV с колонками: question, intent

# ---------------------------
# 2. Предобработка текста
# ---------------------------
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^а-яё\s]', '', text)  # оставляем только русские буквы
    tokens = text.split()  # простой токенизатор
    return ' '.join(tokens)

data['question'] = data['question'].apply(preprocess_text)

# ---------------------------
# 3. Разделение на train/test
# ---------------------------
X = data['question']
y = data['intent']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------
# 4. Модель Naive Bayes
# ---------------------------
vectorizer = CountVectorizer()
X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)

nb_model = MultinomialNB()
nb_model.fit(X_train_counts, y_train)
y_pred_nb = nb_model.predict(X_test_counts)

print("[Naive Bayes] Классификация:")
print(classification_report(y_test, y_pred_nb, zero_division=0))
print("[Naive Bayes] Точность:", accuracy_score(y_test, y_pred_nb))

# ---------------------------
# 5. Модель LSTM
# ---------------------------
max_words = 5000
max_len = 20

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=max_len)
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len)

# Кодируем метки
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)

y_train_cat = to_categorical(y_train_enc)
y_test_cat = to_categorical(y_test_enc)

# Создание модели LSTM
lstm_model = Sequential()
lstm_model.add(Embedding(input_dim=max_words, output_dim=64))
lstm_model.add(LSTM(64, dropout=0.2, recurrent_dropout=0.2))
lstm_model.add(Dense(y_train_cat.shape[1], activation='softmax'))

lstm_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
lstm_model.summary()

# Обучение модели
lstm_model.fit(X_train_pad, y_train_cat, epochs=5, batch_size=32, validation_split=0.1)

# Оценка модели
loss, accuracy = lstm_model.evaluate(X_test_pad, y_test_cat)
print("[LSTM] Точность на тесте:", accuracy)

# ---------------------------
# 6. Функция предсказания
# ---------------------------
def predict_intent(text):
    text_proc = preprocess_text(text)
    seq = tokenizer.texts_to_sequences([text_proc])
    pad = pad_sequences(seq, maxlen=max_len)
    pred = lstm_model.predict(pad)
    intent = le.inverse_transform([np.argmax(pred)])
    return intent[0]

# Пример теста
example_question = "Сколько стоит обучение на факультете ИТ?"
predicted_intent = predict_intent(example_question)
print(f"Вопрос: {example_question}\nПредсказанный интент: {predicted_intent}")

