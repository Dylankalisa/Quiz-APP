import pandas as pd
import numpy as np

# Set the number of users
num_users = 1000

# Generate synthetic data
data = {
    'user_id': range(num_users),
    'recency': np.random.randint(1, 365, size=num_users),
    'frequency': np.random.randint(1, 100, size=num_users),
    'engagement': np.random.rand(num_users)
}

# Create a DataFrame
df = pd.DataFrame(data)

# Create a churn variable based on features
df['churn'] = (
    (df['recency'] > 180) &
    (df['frequency'] < 20) &
    (df['engagement'] < 0.2)
).astype(int)

# Save the DataFrame to a CSV file
df.to_csv('user_activity.csv', index=False)

print("Synthetic data generated and saved to user_activity.csv")
