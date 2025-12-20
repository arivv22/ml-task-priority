import numpy as np
import pandas as pd

def generate_data(n=5000):
    rng = np.random.default_rng(42)

    data = pd.DataFrame({
        "task_category": rng.integers(0, 4, size=n),
        "estimated_minutes": rng.normal(60, 30, size=n).clip(5, 240),
        "days_until_deadline": rng.integers(-5, 30, size=n),
        "tasks_in_backlog": rng.integers(1, 20, size=n),
        "past_delay_ratio": rng.uniform(0, 1, size=n),
        "day_of_week": rng.integers(0, 7, size=n),
    })

    # target logic (simulated human behavior)
    # I designed sythentic data with behavioral assumptions, not randoms labels. 
    # noise to add more inhuman predict
    noise = rng.normal(0, 2.0, size=n)
    score = (
        -0.5 * data["days_until_deadline"]
        + 2 * data["past_delay_ratio"]
        + 0.1 * data["tasks_in_backlog"]
        + noise
    )

    data["priority"] = pd.cut(
        score,
        bins=[-np.inf, -2, 2, np.inf],
        labels=[0, 1, 2]
    )

    return data 

if __name__ == "__main__":
    df = generate_data()
    df.to_csv("data/tasks.csv",index=False)

