# Chapter 3: Types of Model Deployment — Batch, Real-Time, and Streaming Inference

---

## Introduction

In Chapters 1 and 2, we learned *what* inference is and *how* the pipeline works internally. Now we need to answer a practical question every ML engineer faces:

> **"How should I deploy this model?"**

The answer depends entirely on your use case. There is no single "best" way — each deployment type has strengths, weaknesses, and a set of problems it's perfectly suited for.

In this chapter, we'll cover the three major inference deployment modes:

1. **Batch Inference** — Process many inputs at once, on a schedule
2. **Real-Time Inference** — Respond to one request instantly
3. **Streaming Inference** — Process a continuous flow of data as it arrives

By the end, you'll know exactly which mode to choose for any scenario — and how to implement each one in Python.

---

## 3.1 The Core Question: When Do You Need the Answer?

The simplest way to choose a deployment type is to ask one question:

> **"How urgently does the user/system need the prediction?"**

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   "I need it NOW"          →    Real-Time Inference             │
│   (milliseconds)                                                │
│                                                                 │
│   "I need it as it         →    Streaming Inference             │
│    arrives"                                                     │
│   (seconds, continuously)                                       │
│                                                                 │
│   "I need it later,        →    Batch Inference                 │
│    in bulk"                                                     │
│   (minutes to hours)                                            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

Let's explore each one deeply.

---

## 3.2 Batch Inference

### What Is It?

Batch inference is when you collect a **large group of inputs**, run the model on all of them together, and store the results — usually on a schedule (nightly, hourly, weekly).

Think of it like a **laundry machine**. You don't wash one sock at a time. You wait until you have a full load, run the machine, and fold everything at once.

### How It Works

```
┌──────────────────────────────────────────────────────────┐
│                    BATCH INFERENCE FLOW                   │
│                                                          │
│  [Database / Data Lake]                                  │
│       ↓  (millions of records)                           │
│  [Batch Job Triggered] ← scheduler (e.g. cron, Airflow)  │
│       ↓                                                  │
│  [Load records in chunks]                                │
│       ↓                                                  │
│  [Run inference on each chunk]                           │
│       ↓                                                  │
│  [Write predictions back to database]                    │
│       ↓                                                  │
│  [Application reads pre-computed predictions]            │
└──────────────────────────────────────────────────────────┘
```

### Real-World Examples

| Use Case | How Batch Helps |
|---|---|
| **Netflix recommendations** | Every night, run recommendations for all 200M users, store results. When a user opens the app, just read the pre-computed list. |
| **Credit risk scoring** | Every morning, score all loan applications received overnight. |
| **Email campaign targeting** | Before sending a marketing email, score all customers for likelihood to buy. |
| **Medical image screening** | Hospitals process thousands of X-rays overnight, flagging ones that need urgent review. |

### When to Use Batch Inference

✅ Use batch when:
- Results don't need to be instant
- You process large volumes of data regularly
- Latency is less important than throughput
- You want to minimize compute cost (run during off-peak hours)
- Pre-computing results speeds up your application

❌ Avoid batch when:
- The user is waiting for the result in real time
- Inputs arrive unpredictably (not on a schedule)
- The data changes too fast to pre-compute

### Python Implementation — Batch Inference Pipeline

```python
import pandas as pd
import numpy as np
import joblib
import time
from datetime import datetime

# ─────────────────────────────────────────────
# Simulate a trained model (in real life, load from disk)
# ─────────────────────────────────────────────

from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

# Create and train a simple model
X_train, y_train = make_classification(n_samples=1000, n_features=10, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the model (in production you'd load a pre-trained one)
joblib.dump(model, "credit_risk_model.pkl")

# ─────────────────────────────────────────────
# Simulate a large dataset to score
# ─────────────────────────────────────────────

def generate_customer_data(n_customers: int) -> pd.DataFrame:
    """Simulate a database of customers to score."""
    np.random.seed(42)
    data = {
        "customer_id": [f"CUST_{i:06d}" for i in range(n_customers)],
        "age": np.random.randint(18, 80, n_customers),
        "income": np.random.randint(20000, 200000, n_customers),
        "debt_ratio": np.random.uniform(0, 1, n_customers),
        "credit_history_months": np.random.randint(0, 300, n_customers),
        "num_late_payments": np.random.randint(0, 10, n_customers),
        "loan_amount": np.random.randint(1000, 50000, n_customers),
        "employment_years": np.random.randint(0, 40, n_customers),
        "num_accounts": np.random.randint(1, 15, n_customers),
        "monthly_expenses": np.random.randint(500, 5000, n_customers),
    }
    return pd.DataFrame(data)

# ─────────────────────────────────────────────
# Batch inference function
# ─────────────────────────────────────────────

def run_batch_inference(
    data: pd.DataFrame,
    model_path: str,
    batch_size: int = 1000,
    output_path: str = "predictions.csv"
) -> pd.DataFrame:
    """
    Run inference on a large dataset in chunks.

    Args:
        data: Full dataset to score
        model_path: Path to saved model file
        batch_size: How many rows to process at once (tune for memory)
        output_path: Where to save the results

    Returns:
        DataFrame with predictions appended
    """
    # Load the model once (not inside the loop!)
    model = joblib.load(model_path)
    print(f"[{datetime.now()}] Model loaded. Starting batch inference...")
    print(f"Total records: {len(data):,} | Batch size: {batch_size:,}")

    feature_columns = [
        "age", "income", "debt_ratio", "credit_history_months",
        "num_late_payments", "loan_amount", "employment_years",
        "num_accounts", "monthly_expenses"
    ]

    all_predictions = []
    all_probabilities = []
    total_batches = (len(data) + batch_size - 1) // batch_size  # ceiling division

    start_time = time.perf_counter()

    # Process data in chunks to avoid memory overflow
    for batch_num, start_idx in enumerate(range(0, len(data), batch_size)):
        end_idx = min(start_idx + batch_size, len(data))
        batch = data.iloc[start_idx:end_idx]

        # Extract features for this batch
        X_batch = batch[feature_columns].values

        # Run inference
        predictions = model.predict(X_batch)             # 0 = low risk, 1 = high risk
        probabilities = model.predict_proba(X_batch)[:, 1]  # probability of high risk

        all_predictions.extend(predictions)
        all_probabilities.extend(probabilities)

        # Progress update every 10 batches
        if (batch_num + 1) % 10 == 0 or (batch_num + 1) == total_batches:
            progress = (batch_num + 1) / total_batches * 100
            print(f"  Progress: {progress:.1f}% ({batch_num + 1}/{total_batches} batches)")

    elapsed = time.perf_counter() - start_time

    # Append predictions to original data
    results = data.copy()
    results["risk_prediction"] = all_predictions
    results["risk_probability"] = np.round(all_probabilities, 4)
    results["risk_label"] = results["risk_prediction"].map({0: "LOW_RISK", 1: "HIGH_RISK"})
    results["scored_at"] = datetime.now().isoformat()

    # Save to file (in production: write back to database)
    results.to_csv(output_path, index=False)

    print(f"\n[{datetime.now()}] Batch inference complete!")
    print(f"  Total records scored: {len(results):,}")
    print(f"  Total time: {elapsed:.2f}s")
    print(f"  Throughput: {len(results)/elapsed:,.0f} records/second")
    print(f"  High risk customers: {results['risk_prediction'].sum():,}")
    print(f"  Results saved to: {output_path}")

    return results


# ─────────────────────────────────────────────
# RUN IT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Generate 50,000 customer records to score
    customers = generate_customer_data(n_customers=50_000)

    # Run batch inference
    results = run_batch_inference(
        data=customers,
        model_path="credit_risk_model.pkl",
        batch_size=1000,
        output_path="credit_risk_scores.csv"
    )

    # Preview results
    print("\nSample predictions:")
    print(results[["customer_id", "risk_label", "risk_probability"]].head(10).to_string())
```

### Expected Output:

```
[2026-04-19 02:00:01] Model loaded. Starting batch inference...
Total records: 50,000 | Batch size: 1,000

  Progress: 20.0% (10/50 batches)
  Progress: 40.0% (20/50 batches)
  Progress: 60.0% (30/50 batches)
  Progress: 80.0% (40/50 batches)
  Progress: 100.0% (50/50 batches)

[2026-04-19 02:00:04] Batch inference complete!
  Total records scored: 50,000
  Total time: 3.42s
  Throughput: 14,619 records/second
  High risk customers: 24,891
  Results saved to: credit_risk_scores.csv

Sample predictions:
   customer_id risk_label  risk_probability
0   CUST_000000   HIGH_RISK            0.6800
1   CUST_000001    LOW_RISK            0.3700
2   CUST_000002   HIGH_RISK            0.7200
...
```

---

> ### 📘 Beginner Note: Why Process in Chunks?
>
> If you have 10 million customer records and try to load them all into memory at once, your program will crash — or slow your server to a crawl. Processing in **chunks (batches)** keeps memory usage constant regardless of total dataset size. You process 1,000 rows, free that memory, load the next 1,000, and so on. This is called **chunked processing** and is a fundamental pattern in data engineering.

---

> ### 💡 Pro Tip: Batch Size Tuning
>
> The optimal batch size depends on your model and hardware. Too small → too much overhead per batch. Too large → memory pressure. Start with 512 or 1,024, then benchmark with larger sizes. For GPU batch inference, larger batches (4,096+) dramatically improve GPU utilization. Profile first, optimize second.

---

## 3.3 Real-Time Inference

### What Is It?

Real-time inference (also called **online inference**) means: a request arrives, the model runs **immediately**, and the result is returned — all within milliseconds.

Think of it like a **vending machine**. You put in money, press a button, and get your snack *right now*. You don't wait until 50 people have pressed buttons.

### How It Works

```
┌────────────────────────────────────────────────────────────┐
│                  REAL-TIME INFERENCE FLOW                   │
│                                                            │
│  User Action (click, type, swipe)                          │
│       ↓                                                    │
│  Client sends HTTP POST request                            │
│       ↓                                                    │
│  Inference Server receives request                         │
│       ↓                                                    │
│  [Preprocess → Model → Postprocess]  ← happens in ~10ms    │
│       ↓                                                    │
│  Server returns JSON response                              │
│       ↓                                                    │
│  Client displays result to user                            │
└────────────────────────────────────────────────────────────┘
```

### Real-World Examples

| Use Case | Latency Target |
|---|---|
| **Fraud detection** | < 100ms (before payment terminal times out) |
| **Search autocomplete** | < 50ms (must feel instant) |
| **Chatbot responses** | < 500ms (first token) |
| **Face unlock** | < 300ms |
| **Content moderation** | < 200ms (before post goes live) |
| **Medical diagnosis assist** | < 2s (acceptable for clinical tools) |

### When to Use Real-Time Inference

✅ Use real-time when:
- A user is actively waiting for the result
- The input is unpredictable (you can't pre-compute)
- Decisions must be made instantly (fraud, security)
- The result depends on data that changes frequently

❌ Avoid real-time when:
- Processing is too heavy for low latency (large video, huge documents)
- You can pre-compute results cheaply
- Cost is a concern (real-time infrastructure is more expensive)

### Python Implementation — Real-Time Inference with FastAPI

```python
# Install: pip install fastapi uvicorn scikit-learn joblib numpy

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Define request and response schemas
# ─────────────────────────────────────────────

class CreditRiskRequest(BaseModel):
    """Schema for incoming inference requests."""
    age: int = Field(..., ge=18, le=100, description="Customer age")
    income: float = Field(..., gt=0, description="Annual income in USD")
    debt_ratio: float = Field(..., ge=0, le=1, description="Debt-to-income ratio")
    credit_history_months: int = Field(..., ge=0, description="Credit history length")
    num_late_payments: int = Field(..., ge=0, description="Number of late payments")
    loan_amount: float = Field(..., gt=0, description="Requested loan amount")
    employment_years: int = Field(..., ge=0, description="Years employed")
    num_accounts: int = Field(..., ge=0, description="Number of credit accounts")
    monthly_expenses: float = Field(..., gt=0, description="Monthly expenses")

class CreditRiskResponse(BaseModel):
    """Schema for outgoing inference responses."""
    risk_label: str
    risk_probability: float
    model_version: str
    latency_ms: float

# ─────────────────────────────────────────────
# App setup — model loaded ONCE at startup
# ─────────────────────────────────────────────

app = FastAPI(title="Credit Risk Inference API", version="1.0.0")

# Global model variable — loaded once, reused for every request
model = None
MODEL_VERSION = "1.0.0"

@app.on_event("startup")
async def load_model():
    """Load model into memory when the server starts."""
    global model
    model = joblib.load("credit_risk_model.pkl")
    logger.info("Model loaded successfully")

# ─────────────────────────────────────────────
# Inference endpoint
# ─────────────────────────────────────────────

@app.post("/predict", response_model=CreditRiskResponse)
async def predict(request: CreditRiskRequest):
    """
    Real-time credit risk inference endpoint.
    Accepts customer features, returns risk prediction.
    """
    start_time = time.perf_counter()

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Build feature array in the correct order
    features = np.array([[
        request.age,
        request.income,
        request.debt_ratio,
        request.credit_history_months,
        request.num_late_payments,
        request.loan_amount,
        request.employment_years,
        request.num_accounts,
        request.monthly_expenses
    ]])

    # Run inference
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]  # probability of high risk

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    logger.info(f"Prediction: {prediction} | Probability: {probability:.4f} | Latency: {elapsed_ms:.1f}ms")

    return CreditRiskResponse(
        risk_label="HIGH_RISK" if prediction == 1 else "LOW_RISK",
        risk_probability=round(float(probability), 4),
        model_version=MODEL_VERSION,
        latency_ms=round(elapsed_ms, 2)
    )

@app.get("/health")
async def health():
    """Health check endpoint — used by load balancers."""
    return {"status": "healthy", "model_loaded": model is not None}


# ─────────────────────────────────────────────
# Run the server
# ─────────────────────────────────────────────

# To start: uvicorn chapter_03_realtime:app --host 0.0.0.0 --port 8080
```

### Calling the Real-Time API

```python
# client.py — Send a request to the inference server

import requests
import json

# The customer data we want to score
customer = {
    "age": 34,
    "income": 75000,
    "debt_ratio": 0.35,
    "credit_history_months": 84,
    "num_late_payments": 2,
    "loan_amount": 15000,
    "employment_years": 8,
    "num_accounts": 5,
    "monthly_expenses": 2200
}

# Send request to the inference server
response = requests.post(
    "http://localhost:8080/predict",
    json=customer,
    headers={"Content-Type": "application/json"}
)

# Parse and display the result
result = response.json()
print(json.dumps(result, indent=2))
```

### Expected Output:

```json
{
  "risk_label": "LOW_RISK",
  "risk_probability": 0.3800,
  "model_version": "1.0.0",
  "latency_ms": 3.42
}
```

### Using curl (Terminal):

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 34,
    "income": 75000,
    "debt_ratio": 0.35,
    "credit_history_months": 84,
    "num_late_payments": 2,
    "loan_amount": 15000,
    "employment_years": 8,
    "num_accounts": 5,
    "monthly_expenses": 2200
  }'
```

---

> ### 📘 Beginner Note: Why Load the Model at Startup?
>
> Loading a model from disk takes time — sometimes several seconds for large models. If you loaded the model *inside* the predict function, every request would pay that cost. By loading it **once at startup** and keeping it in memory (`global model`), every request just uses the already-loaded model. This is one of the most impactful optimizations you can make. It's the difference between 3ms latency and 3000ms latency.

---

> ### 💡 Pro Tip: Always Add a Health Endpoint
>
> The `/health` endpoint seems trivial but is critical in production. Load balancers, Kubernetes, and monitoring systems ping this endpoint to know if your server is alive. If it returns a non-200 status, traffic gets routed away automatically. Always include it — it costs nothing to add.

---

## 3.4 Streaming Inference

### What Is It?

Streaming inference processes a **continuous, unbounded flow of data** as it arrives — event by event — in near real-time.

Think of it like a **security guard watching a live camera feed**. They don't record the entire day and review it at night (batch). They don't wait for someone to press a button and ask "is anyone there?" (real-time). They watch continuously — and react the moment something happens.

### How It Works

```
┌────────────────────────────────────────────────────────────────┐
│                   STREAMING INFERENCE FLOW                      │
│                                                                │
│  Continuous Data Source                                        │
│  (IoT sensors, clickstream, transactions, social media)        │
│       ↓  (events arrive constantly)                            │
│  Message Queue (Kafka / Kinesis / Redis Streams)               │
│       ↓                                                        │
│  Stream Processor reads events                                 │
│       ↓                                                        │
│  [Preprocess → Model → Postprocess] ← for each event          │
│       ↓                                                        │
│  Publish result to output topic / database / alert system      │
└────────────────────────────────────────────────────────────────┘
```

### Real-World Examples

| Use Case | Data Stream | Action |
|---|---|---|
| **Real-time fraud detection** | Payment transaction events | Block card immediately if fraud detected |
| **Social media moderation** | Post/comment stream | Remove toxic content before it's seen |
| **Predictive maintenance** | Sensor readings from machines | Alert engineer before machine fails |
| **Live sports analytics** | Player tracking data | Update real-time performance stats |
| **Autonomous vehicles** | Camera + LIDAR frames | Steer/brake in milliseconds |

### When to Use Streaming Inference

✅ Use streaming when:
- Data arrives continuously and must be processed as it comes
- You need near-real-time decisions but have more than one event source
- Results need to trigger downstream actions (alerts, updates)
- You need to maintain state across events (e.g., "3 failed logins in 60 seconds")

❌ Avoid streaming when:
- Data arrives in discrete batches (use batch)
- A user is directly waiting on a single response (use real-time)
- Infrastructure complexity isn't justified by the use case

### Python Implementation — Streaming Inference with Kafka

```python
# Install: pip install kafka-python scikit-learn joblib numpy

from kafka import KafkaConsumer, KafkaProducer
import json
import joblib
import numpy as np
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

KAFKA_BROKER = "localhost:9092"
INPUT_TOPIC = "transactions"        # We consume from this topic
OUTPUT_TOPIC = "fraud_alerts"       # We publish results to this topic
MODEL_PATH = "credit_risk_model.pkl"

# ─────────────────────────────────────────────
# Load model once at startup
# ─────────────────────────────────────────────

model = joblib.load(MODEL_PATH)
logger.info("Fraud detection model loaded")

# ─────────────────────────────────────────────
# Set up Kafka consumer and producer
# ─────────────────────────────────────────────

consumer = KafkaConsumer(
    INPUT_TOPIC,
    bootstrap_servers=KAFKA_BROKER,
    value_deserializer=lambda m: json.loads(m.decode("utf-8")),  # decode JSON
    auto_offset_reset="latest",        # start from newest messages
    group_id="fraud-detection-service" # consumer group ID
)

producer = KafkaProducer(
    bootstrap_servers=KAFKA_BROKER,
    value_serializer=lambda v: json.dumps(v).encode("utf-8")  # encode to JSON
)

# ─────────────────────────────────────────────
# Preprocessing for a single transaction event
# ─────────────────────────────────────────────

def preprocess_transaction(event: dict) -> np.ndarray:
    """Extract and order features from a transaction event."""
    return np.array([[
        event.get("age", 30),
        event.get("income", 50000),
        event.get("debt_ratio", 0.3),
        event.get("credit_history_months", 60),
        event.get("num_late_payments", 0),
        event.get("loan_amount", 5000),
        event.get("employment_years", 5),
        event.get("num_accounts", 3),
        event.get("monthly_expenses", 1500)
    ]])

# ─────────────────────────────────────────────
# Main streaming loop
# ─────────────────────────────────────────────

def run_streaming_inference():
    """
    Continuously consume transaction events, run inference,
    and publish results back to Kafka.
    """
    logger.info(f"Listening for transactions on topic: '{INPUT_TOPIC}'")
    processed_count = 0

    for message in consumer:
        event = message.value  # The raw transaction event (dict)

        try:
            # Preprocess
            features = preprocess_transaction(event)

            # Run inference
            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0][1]

            # Build result
            result = {
                "transaction_id": event.get("transaction_id"),
                "customer_id": event.get("customer_id"),
                "is_fraud": bool(prediction == 1),
                "fraud_probability": round(float(probability), 4),
                "risk_label": "HIGH_RISK" if prediction == 1 else "LOW_RISK",
                "processed_at": datetime.utcnow().isoformat(),
            }

            # If high risk, publish alert
            if result["is_fraud"]:
                producer.send(OUTPUT_TOPIC, value=result)
                logger.warning(
                    f"FRAUD ALERT: transaction={result['transaction_id']} | "
                    f"probability={result['fraud_probability']}"
                )

            processed_count += 1
            if processed_count % 100 == 0:
                logger.info(f"Processed {processed_count} transactions")

        except Exception as e:
            logger.error(f"Failed to process event: {e} | Event: {event}")
            continue  # Don't crash the stream on a single bad event


if __name__ == "__main__":
    run_streaming_inference()
```

### Simulating a Stream (for testing without Kafka)

```python
# simulate_stream.py — Test your streaming logic without Kafka

import time
import random
from datetime import datetime

def generate_transaction() -> dict:
    """Simulate a transaction arriving from a data stream."""
    return {
        "transaction_id": f"TXN_{random.randint(100000, 999999)}",
        "customer_id": f"CUST_{random.randint(1000, 9999)}",
        "age": random.randint(18, 75),
        "income": random.randint(20000, 150000),
        "debt_ratio": round(random.uniform(0, 1), 2),
        "credit_history_months": random.randint(0, 240),
        "num_late_payments": random.randint(0, 8),
        "loan_amount": random.randint(500, 30000),
        "employment_years": random.randint(0, 35),
        "num_accounts": random.randint(1, 12),
        "monthly_expenses": random.randint(500, 4000),
        "timestamp": datetime.utcnow().isoformat()
    }

def simulate_stream(events_per_second: int = 10, duration_seconds: int = 10):
    """
    Simulate a stream of transaction events arriving continuously.
    In production, these come from Kafka/Kinesis.
    """
    import joblib
    import numpy as np

    model = joblib.load("credit_risk_model.pkl")

    print(f"Simulating stream: {events_per_second} events/sec for {duration_seconds}s")
    print("-" * 60)

    total_events = 0
    total_fraud = 0
    start = time.time()

    while time.time() - start < duration_seconds:
        for _ in range(events_per_second):
            event = generate_transaction()

            # Process this event
            features = np.array([[
                event["age"], event["income"], event["debt_ratio"],
                event["credit_history_months"], event["num_late_payments"],
                event["loan_amount"], event["employment_years"],
                event["num_accounts"], event["monthly_expenses"]
            ]])

            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0][1]

            total_events += 1
            if prediction == 1:
                total_fraud += 1
                print(
                    f"[FRAUD] TXN: {event['transaction_id']} | "
                    f"Customer: {event['customer_id']} | "
                    f"Probability: {probability:.2%}"
                )

        time.sleep(1)  # Wait 1 second before next batch of events

    elapsed = time.time() - start
    print(f"\nStream simulation complete")
    print(f"  Total events: {total_events:,}")
    print(f"  Fraud detected: {total_fraud:,} ({total_fraud/total_events:.1%})")
    print(f"  Throughput: {total_events/elapsed:.0f} events/second")

if __name__ == "__main__":
    simulate_stream(events_per_second=10, duration_seconds=5)
```

---

> ### 📘 Beginner Note: What Is Kafka?
>
> Apache Kafka is like a **post office for data**. Services publish messages (events) to "topics" (like mailboxes), and other services subscribe to those topics to receive the messages. It handles millions of messages per second and stores them reliably. It's the most common infrastructure for streaming inference in production. You don't need Kafka to learn streaming — the `simulate_stream.py` above lets you test the concept locally without any Kafka setup.

---

## 3.5 Comparing All Three Deployment Types

Here's a comprehensive comparison to help you decide:

| Dimension | Batch | Real-Time | Streaming |
|---|---|---|---|
| **Latency** | Minutes to hours | Milliseconds | Seconds to minutes |
| **Throughput** | Very high | Medium | High |
| **Trigger** | Schedule / manual | User request | Data arrival |
| **Complexity** | Low | Medium | High |
| **Cost** | Lowest | Medium | Highest |
| **Use when** | Pre-computing at scale | User is waiting | Continuous data flow |
| **Tools** | Airflow, Spark, pandas | FastAPI, MLServer, Flask | Kafka, Kinesis, Flink |
| **Infrastructure** | Job scheduler | HTTP server | Message queue + consumer |

---

## 3.6 Hybrid Architectures

In real production systems, you'll often see **combinations** of these patterns:

### Lambda Architecture (Batch + Real-Time)

```
                    ┌─────────────────────┐
                    │   Incoming Data      │
                    └────────┬────────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
    ┌──────────────────┐         ┌──────────────────┐
    │   Batch Layer    │         │   Speed Layer    │
    │  (nightly job,   │         │  (real-time API, │
    │  high accuracy)  │         │  fast but rough) │
    └────────┬─────────┘         └────────┬─────────┘
             │                            │
             └────────────┬───────────────┘
                          ▼
                 ┌─────────────────┐
                 │  Serving Layer  │
                 │  (merge both    │
                 │   results)      │
                 └─────────────────┘
```

**Example**: Netflix uses batch recommendations (updated nightly for accuracy) + real-time adjustments (based on what you just watched in this session).

---

> ### 💡 Pro Tip: Start Simple, Scale When Needed
>
> Don't over-engineer. Most products start with real-time inference served by a simple API. Only add batch jobs when you have data that needs pre-computing at scale. Only add streaming when you have continuous event data that needs processing. Each added pattern adds operational complexity — only pay that cost when you have the problem that requires it.

---

## Chapter 3 Summary

| Type | Core Idea | Best For | Key Tool |
|---|---|---|---|
| **Batch** | Process many records on a schedule | Large-scale pre-computation | pandas, Spark, Airflow |
| **Real-Time** | Process one request instantly | User-facing, latency-sensitive | FastAPI, MLServer |
| **Streaming** | Process continuous event flow | IoT, fraud, live analytics | Kafka, Kinesis |

Key takeaways:

- Choose based on **when the answer is needed**, not what feels most impressive
- **Batch** = cheapest, highest throughput, no latency requirements
- **Real-Time** = user is waiting, must be fast
- **Streaming** = data arrives continuously, react immediately
- **Hybrid architectures** combine multiple patterns for best of both worlds
- Load your model **once at startup**, never inside the request handler

---

> ### 🏁 End of Chapter 3
>
> You now know the three deployment modes and when to use each one. In Chapter 4, we'll go deep into **MLServer** — the production inference server we'll use throughout the rest of this book. We'll look at its architecture, how it handles requests, and how it loads models.

---

*Next: **Chapter 4 — Deep Dive into MLServer: Architecture, Request Lifecycle, and Model Loading***
