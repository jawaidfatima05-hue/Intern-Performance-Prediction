import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Hum data direct yahan bana rahe hain taake error na aaye
data = {
    'Completion_Time_Hours': [10, 25, 12, 35, 18, 40, 28, 32, 8, 25, 14, 38, 20, 30, 11, 24, 42, 19, 33, 15],
    'Feedback_Rating': [4.8, 2.5, 4.7, 2.0, 4.0, 1.8, 3.0, 2.8, 5.0, 3.2, 4.6, 2.2, 3.8, 2.9, 4.9, 3.4, 1.5, 3.9, 2.6, 4.5],
    'Attendance_Percentage': [98, 60, 96, 50, 90, 45, 75, 65, 100, 80, 92, 55, 88, 70, 97, 82, 40, 89, 62, 95],
    'Performance_Score': [9.5, 4.0, 9.2, 3.0, 8.0, 2.5, 6.0, 5.0, 10.0, 6.5, 8.8, 3.5, 7.8, 5.5, 9.7, 7.0, 2.0, 7.9, 4.5, 9.0]
}

df = pd.DataFrame(data)

# Model banana
X = df[['Completion_Time_Hours', 'Feedback_Rating', 'Attendance_Percentage']]
y = df['Performance_Score']

model = RandomForestRegressor()
model.fit(X, y)

print("Mubarak ho! Model bina kisi error ke train ho gaya hai.")

# Check karne ke liye
test_intern = [[10, 4.8, 98]]
score = model.predict(test_intern)
print(f"Is intern ka predicted score hai: {score[0]}")
