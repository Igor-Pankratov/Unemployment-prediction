import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Загрузка данных
df = pd.read_excel("Безработица.xlsx")

# Разделение на признаки и целевую переменную
X = df.drop('Безработица в %', axis=1)
y = df['Безработица в %']

# Масштабирование данных
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Обучение модели на ВСЕХ данных
model = RandomForestRegressor(random_state=42)
model.fit(X_scaled, y)

# Получение данных от пользователя
print("Введите данные для прогноза безработицы:")
user_data = []
for column in X.columns:
    value = float(input(f"Введите {column}: "))
    user_data.append(value)

# Прогнозирование
user_scaled = scaler.transform([user_data])
prediction = model.predict(user_scaled)[0]

print(f"Уровень безработицы - {prediction:.1f}%")