import pandas as pd
import random

# Список возможных intent (категорий)
intents = ["поступление", "общежитие", "стипендии", "стоимость", "факультеты", "экзамены"]

# Генерация 4360 вопросов
questions = [f"Пример вопроса №{i+1}" for i in range(4360)]
assigned_intents = [random.choice(intents) for _ in range(4360)]

# Создание DataFrame
data = pd.DataFrame({
    "question": questions,
    "intent": assigned_intents
})

# Сохранение в CSV
data.to_csv(r"D:\Робота\2024\48466865 Преддипломная практика\Правка\questions_4360.csv", index=False, encoding="utf-8-sig")

print("CSV с 4360 строками успешно создан!")


