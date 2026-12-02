import numpy as np
import pandas as pd

np.random.seed(42)

locations = [
    "Library",
    "Canteen",
    "Gym",
    "Academic Block",
    "Sports Complex"
]

days = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

weather_types = ["Sunny", "Cloudy", "Rainy"]

capacities = {
    "Library": 200,
    "Canteen": 300,
    "Gym": 100,
    "Academic Block": 500,
    "Sports Complex": 250
}

records = []

for _ in range(1500):

    location = np.random.choice(locations)
    day = np.random.choice(days)
    hour = np.random.randint(8, 23)
    temperature = np.random.randint(18, 41)
    weather = np.random.choice(weather_types)

    exam_week = np.random.choice([0, 1], p=[0.8, 0.2])
    event = np.random.choice([0, 1], p=[0.85, 0.15])

    count = 10

    if location == "Library":
        count += 30
        if hour in [16, 17, 18, 19, 20]:
            count += 60
        if exam_week:
            count += 45

    elif location == "Canteen":
        if hour in [12, 13, 14, 19, 20]:
            count += 130

    elif location == "Gym":
        if hour in [17, 18, 19, 20]:
            count += 45

    elif location == "Academic Block":
        if 9 <= hour <= 16:
            count += 180

    elif location == "Sports Complex":
        if hour in [16, 17, 18, 19]:
            count += 100

    if day == "Sunday":
        count -= 40
    elif day == "Saturday":
        count -= 15

    if event:
        count += 60

    if weather == "Rainy":
        count -= 10

    if temperature > 35:
        count -= 10

    count += np.random.normal(0, 20)

    capacity = capacities[location]

    count = int(np.clip(count, 0, capacity))

    utilization = (count / capacity) * 100

    if utilization < 35:
        crowd_level = "Low"
    elif utilization <= 70:
        crowd_level = "Moderate"
    else:
        crowd_level = "High"

    records.append({
        "location": location,
        "day_of_week": day,
        "hour": hour,
        "temperature": temperature,
        "weather": weather,
        "exam_week": exam_week,
        "event": event,
        "student_count": count,
        "capacity": capacity,
        "crowd_level": crowd_level
    })

df = pd.DataFrame(records)

df.to_csv("campus_data.csv", index=False)

print("CampusPulse AI dataset created successfully!")
print("Total records:", len(df))

print("\nCrowd Level Distribution:")
print(df["crowd_level"].value_counts())

print("\nFirst five records:")
print(df.head())