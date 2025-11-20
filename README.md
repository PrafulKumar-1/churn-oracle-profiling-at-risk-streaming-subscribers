```markdown
# Churn Oracle: Profiling At-Risk Streaming Subscribers

## Overview

This project aims to predict subscriber churn for a video streaming service. By analyzing viewing habits and demographic data, we leverage machine learning techniques to identify patterns and predict which customers are most likely to cancel their subscriptions. This information allows the streaming service to proactively engage with at-risk subscribers and implement retention strategies.

## How to Run

1.  **Clone the repository:**

    ```bash
    git clone <repository_url>
    cd churn-oracle
    ```

2.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the main script:**

    ```bash
    python main.py
    ```

## Example Output

Running `main.py` will train a churn prediction model and output a list of subscribers predicted to churn, along with a probability score indicating the likelihood of churn.  The output will likely be presented in a tabular format (e.g., CSV or printed to the console) displaying subscriber IDs and their corresponding churn probabilities.  For example:

```
Subscriber ID,Churn Probability
12345,0.85
67890,0.22
13579,0.91
...
```

The specific format and content of the output may vary depending on the model and configuration used.  Refer to the comments within `main.py` for details on how to configure the output format.
```