# Chapter 2: End-to-End Inference Pipeline — From Raw Input to Final Output

---

## Introduction

In Chapter 1, we established what inference *is*. Now we're going to pull back the curtain and look at **exactly what happens** between the moment a user sends a request and the moment they receive a response.

This chapter is the heart of the book. Everything else — MLServer, optimization, scaling — is just an elaboration of what you'll learn here.

By the end of this chapter you'll understand:

- Every stage of the inference pipeline
- Why each stage exists and what breaks without it
- How data is transformed at each step
- What a real pipeline looks like in Python code

---

## 2.1 The Big Picture: Pipeline as an Assembly Line

Think of an inference pipeline like a **car assembly line**.

A raw frame enters one end. It passes through welding, painting, electrical, upholstery — each station transforms it. A finished car comes out the other end. No single station builds the whole car, but skip one station and the car is incomplete or broken.

Your inference pipeline works identically:

```
┌──────────┐    ┌──────────────┐    ┌───────────┐    ┌───────────────┐    ┌──────────┐
│          │    │              │    │           │    │               │    │          │
│  INPUT   │───▶│ PREPROCESS   │───▶│   MODEL   │───▶│ POSTPROCESS   │───▶│  OUTPUT  │
│          │    │              │    │           │    │               │    │          │
└──────────┘    └──────────────┘    └───────────┘    └───────────────┘    └──────────┘

 Raw data       Clean, formatted     Weights do      Raw predictions      Human/app
 from user      numerical tensors    the math        transformed          readable result
```

Let's walk through each station in detail.

---

## 2.2 Stage 1 — Input

### What Is It?

The input is whatever the **outside world sends** to your system. It could be:

- A JSON payload from a mobile app
- An image uploaded via a web form
- A stream of sensor readings from an IoT device
- A row of tabular data from a database
- A spoken audio clip from a voice assistant

### The Problem With Raw Inputs

Raw inputs are **messy and inconsistent**. Users send:

- Images in JPEG, PNG, WebP, HEIC formats
- Text in different languages, with emojis, with typos
- Numbers as strings (`"42"` instead of `42`)
- Missing fields
- Malformed JSON

Your pipeline must handle all of this gracefully — or reject bad inputs clearly.

### What a Raw Input Looks Like

Here's a REST API request for a sentiment analysis model:

```json
POST /v2/models/sentiment-classifier/infer

{
  "inputs": [
    {
      "name": "text_input",
      "shape": [1],
      "datatype": "BYTES",
      "data": ["This product is absolutely amazing! Best purchase ever."]
    }
  ]
}
```

This is the **V2 Inference Protocol** format — the standard MLServer uses. We'll cover it in depth in Chapter 6.

---

> ### 📘 Beginner Note: What Is a Protocol?
>
> A protocol is just an **agreed-upon format for communication**. Like how a formal letter always has "Dear X" at the top and "Sincerely" at the bottom — both sides know what to expect. The V2 Inference Protocol defines exactly how inference requests and responses should be structured, so any client can talk to any server without custom code.

---

## 2.3 Stage 2 — Preprocessing

### What Is It?

Preprocessing is the **translation layer** between the raw world and the model's mathematical world.

Models don't understand words, images, or audio. They only understand **numbers** — specifically, tensors (multi-dimensional arrays of numbers). Preprocessing transforms your raw input into that format.

### Why Is This Critical?

A model is trained on data in a **specific format**. If you feed it data in a different format, you get garbage output — or an outright error. The model has no way to tell you "hey, you formatted this wrong." It just silently produces nonsense.

> **Garbage in → Garbage out**
>
> This is one of the oldest rules in computing, and it applies doubly to ML inference.

### Common Preprocessing Operations

#### For Text (NLP Models):

```python
# Raw input: a string
raw_text = "This product is absolutely amazing!"

# Step 1: Lowercasing
text = raw_text.lower()
# "this product is absolutely amazing!"

# Step 2: Tokenization — split text into tokens
# (using a tokenizer like HuggingFace's)
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
tokens = tokenizer(text, return_tensors="pt", padding=True, truncation=True)

# Step 3: Output is now a tensor the model can consume
# tokens = {
#   'input_ids': tensor([[101, 2023, 4031, ...]]),
#   'attention_mask': tensor([[1, 1, 1, ...]])
# }
```

#### For Images (Vision Models):

```python
from PIL import Image
import torchvision.transforms as transforms
import torch

# Raw input: an image file path or bytes
raw_image = Image.open("dog_photo.jpg")

# Step 1: Define the preprocessing pipeline
preprocess = transforms.Compose([
    transforms.Resize(256),           # Resize to 256px on shorter side
    transforms.CenterCrop(224),       # Crop to 224x224 (ResNet input size)
    transforms.ToTensor(),            # Convert PIL image to tensor [0.0, 1.0]
    transforms.Normalize(             # Normalize using ImageNet stats
        mean=[0.485, 0.456, 0.406],   # These are fixed values from ImageNet
        std=[0.229, 0.224, 0.225]
    )
])

# Step 2: Apply the pipeline
input_tensor = preprocess(raw_image)

# Step 3: Add batch dimension (model expects batches)
input_batch = input_tensor.unsqueeze(0)  # Shape: [1, 3, 224, 224]

print(input_batch.shape)  # torch.Size([1, 3, 224, 224])
```

#### For Tabular Data (Classic ML Models):

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np

# Raw input: a dictionary of feature values
raw_input = {
    "age": 34,
    "income": 75000,
    "loan_amount": "12000",   # Accidentally sent as string
    "credit_score": None      # Missing value!
}

# Step 1: Convert to DataFrame
df = pd.DataFrame([raw_input])

# Step 2: Fix data types
df["loan_amount"] = pd.to_numeric(df["loan_amount"])

# Step 3: Handle missing values
df["credit_score"] = df["credit_score"].fillna(650)  # fill with median

# Step 4: Scale numerical features
scaler = StandardScaler()
scaled = scaler.transform(df)  # scaler was fit during training

print(scaled)
# [[ 0.42  1.23 -0.87  0.15 ]]  ← normalized numbers, ready for model
```

---

> ### 💡 Pro Tip: Save Your Preprocessors
>
> Whatever transformations you apply during training (scalers, tokenizers, encoders), you **must save them** and use the exact same ones during inference. If you fit a new `StandardScaler` at inference time, it will use different statistics than training and your model will output wrong predictions — even if the model itself is perfect. Always serialize your preprocessing artifacts alongside your model.

---

### Preprocessing Checklist

| Task | Why It Matters |
|---|---|
| Type validation | Catch strings where numbers are expected |
| Missing value handling | Models break on NaN/null |
| Resizing / reshaping | Model expects fixed input dimensions |
| Normalization / scaling | Consistent numeric ranges improve model behavior |
| Encoding | Convert categories to numbers |
| Tokenization | Convert text to token IDs |
| Batching | Group single inputs into batches for efficiency |

---

## 2.4 Stage 3 — Model Execution

### What Is It?

This is the stage where the actual **mathematical computation** happens. Your preprocessed tensor goes *in*, and raw prediction scores come *out*.

### What's Happening Inside?

At its core, a neural network is just a massive chain of **matrix multiplications and activation functions**. Here's a simplified view:

```
Input Tensor
     ↓
[Layer 1: weights × input + bias → activation]
     ↓
[Layer 2: weights × output_1 + bias → activation]
     ↓
[Layer 3: weights × output_2 + bias → activation]
     ↓
     ...
     ↓
[Output Layer: final raw scores]
     ↓
Raw Output Tensor (logits)
```

For a sentiment classifier with 2 classes (positive/negative), the output might look like:

```
logits = [2.34, -1.12]   ← raw scores before postprocessing
```

Those numbers don't mean anything yet to a human. That's what postprocessing is for.

### A Simple Forward Pass in PyTorch

```python
import torch

# Assume model is already loaded
model.eval()  # Put model in evaluation mode (disables dropout, etc.)

# Assume input_tensor is our preprocessed data
with torch.no_grad():        # Disable gradient computation (not needed for inference)
    output = model(input_tensor)   # This runs the forward pass

print(output)
# tensor([[ 2.3401, -1.1234]])  ← raw logits
```

---

> ### 📘 Beginner Note: `model.eval()` and `torch.no_grad()`
>
> These two lines are **essential** during inference and beginners often forget them.
>
> - `model.eval()` — tells the model "we're not training anymore." Some layers (like Dropout and BatchNorm) behave differently during training vs inference. This switch ensures consistent, correct behavior.
>
> - `torch.no_grad()` — tells PyTorch "don't track gradients." During training, PyTorch stores gradients to update weights. During inference, you don't need this and it wastes memory. This makes inference faster and uses less RAM.

---

### Model Execution in Different Frameworks

The actual API call varies by framework, but the concept is identical:

```python
# PyTorch
with torch.no_grad():
    output = model(input_tensor)

# TensorFlow / Keras
output = model.predict(input_array)

# scikit-learn
output = model.predict(X)          # for class labels
output = model.predict_proba(X)    # for probabilities

# ONNX Runtime (framework-agnostic)
import onnxruntime as ort
session = ort.InferenceSession("model.onnx")
output = session.run(None, {"input": input_array})
```

We'll explore these in detail in Chapter 7.

---

## 2.5 Stage 4 — Postprocessing

### What Is It?

The model gives you raw numbers. Postprocessing **transforms those raw numbers into something useful**.

This stage is often underestimated, but it's where predictions become *meaningful*.

### Common Postprocessing Operations

#### Softmax — Turning Logits Into Probabilities

Raw scores (logits) can be any number: negative, positive, large, small. Softmax converts them into **probabilities that sum to 1.0**:

```python
import torch
import torch.nn.functional as F

# Raw model output (logits)
logits = torch.tensor([2.34, -1.12, 0.58, -0.93, 1.45])

# Apply softmax
probabilities = F.softmax(logits, dim=0)

print(probabilities)
# tensor([0.4821, 0.0149, 0.0812, 0.0181, 0.3917])
# These now sum to ~1.0 ✓

# Get the predicted class
predicted_class = torch.argmax(probabilities).item()
print(predicted_class)  # 0 ← class with highest probability
```

#### Thresholding — Binary Decisions

For binary classification (yes/no, fraud/not fraud):

```python
probability_of_fraud = 0.89  # model output

# Apply a threshold
THRESHOLD = 0.75
is_fraud = probability_of_fraud > THRESHOLD

print(is_fraud)  # True → flag this transaction
```

#### Decoding — Converting Token IDs Back to Text

For language models:

```python
# Model outputs token IDs
output_ids = [101, 2023, 2003, 1037, 3231, 102]

# Decode back to human-readable text
decoded_text = tokenizer.decode(output_ids, skip_special_tokens=True)
print(decoded_text)  # "this is a test"
```

#### Non-Maximum Suppression (NMS) — For Object Detection

When a detection model finds 47 overlapping bounding boxes around one dog:

```python
import torchvision.ops as ops

boxes = torch.tensor([...])       # 47 candidate boxes
scores = torch.tensor([...])      # confidence scores for each

# NMS removes overlapping boxes, keeps the best one
keep_indices = ops.nms(boxes, scores, iou_threshold=0.5)

final_boxes = boxes[keep_indices]   # now maybe just 3 clean detections
```

---

> ### 💡 Pro Tip: Postprocessing Belongs in the Server
>
> A common mistake is doing postprocessing on the *client side* (in the mobile app or browser). Always do it on the *server side*, inside your inference pipeline. Why? Because if you update your model and the postprocessing logic needs to change, you'd have to update every client. Keep the logic centralized and versioned with the model.

---

## 2.6 Stage 5 — Output

### What Is It?

The final stage is packaging the postprocessed result into a **response** and sending it back to the caller.

### What Makes a Good Output?

A well-designed inference output should be:

1. **Human readable** (or easily machine-parseable)
2. **Clearly structured** (consistent schema)
3. **Informative** (includes confidence scores, not just labels)
4. **Fast to serialize** (JSON is universal, but binary formats are faster)

### Example Output Formats

#### Sentiment Classification Response:

```json
{
  "model_name": "sentiment-classifier",
  "model_version": "1.0.0",
  "outputs": [
    {
      "name": "sentiment",
      "datatype": "BYTES",
      "shape": [1],
      "data": ["positive"]
    },
    {
      "name": "confidence",
      "datatype": "FP32",
      "shape": [1],
      "data": [0.9621]
    }
  ]
}
```

#### Object Detection Response:

```json
{
  "model_name": "yolo-v8",
  "outputs": [
    {
      "name": "detections",
      "data": [
        {
          "label": "dog",
          "confidence": 0.97,
          "bounding_box": {"x": 120, "y": 45, "width": 200, "height": 180}
        },
        {
          "label": "frisbee",
          "confidence": 0.84,
          "bounding_box": {"x": 310, "y": 200, "width": 80, "height": 80}
        }
      ]
    }
  ]
}
```

---

## 2.7 Putting It All Together — A Complete Python Example

Let's write a **complete end-to-end pipeline** for a text sentiment classifier:

```python
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ─────────────────────────────────────────────
# SETUP — Load model and tokenizer (done once at startup)
# ─────────────────────────────────────────────

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

# Load the tokenizer (handles text → token IDs conversion)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load the model weights
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()  # Switch to inference mode

# Label mapping: model outputs index 0 or 1
LABELS = {0: "NEGATIVE", 1: "POSITIVE"}

# ─────────────────────────────────────────────
# STAGE 1 — INPUT
# ─────────────────────────────────────────────

def receive_input(raw_text: str) -> str:
    """
    Simulate receiving input from an API request.
    In production, this comes from an HTTP POST body.
    """
    # Basic validation
    if not raw_text or not isinstance(raw_text, str):
        raise ValueError("Input must be a non-empty string")
    if len(raw_text) > 512:
        raise ValueError("Input exceeds maximum length of 512 characters")
    return raw_text

# ─────────────────────────────────────────────
# STAGE 2 — PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(text: str) -> dict:
    """
    Convert raw text into token tensors the model understands.
    """
    # Tokenize: converts text to input_ids and attention_mask
    encoded = tokenizer(
        text,
        return_tensors="pt",    # Return PyTorch tensors
        padding=True,           # Pad to consistent length
        truncation=True,        # Cut off if too long
        max_length=512          # Maximum token length
    )
    return encoded

# ─────────────────────────────────────────────
# STAGE 3 — MODEL EXECUTION
# ─────────────────────────────────────────────

def run_model(encoded_input: dict) -> torch.Tensor:
    """
    Run the forward pass through the model.
    Returns raw logits (not yet probabilities).
    """
    with torch.no_grad():   # No gradient tracking needed for inference
        outputs = model(**encoded_input)   # Unpack dict as keyword args
    return outputs.logits   # Shape: [1, 2] for binary classification

# ─────────────────────────────────────────────
# STAGE 4 — POSTPROCESSING
# ─────────────────────────────────────────────

def postprocess(logits: torch.Tensor) -> dict:
    """
    Convert raw logits into human-readable predictions with confidence scores.
    """
    # Convert logits to probabilities
    probabilities = F.softmax(logits, dim=-1)

    # Get the predicted class index
    predicted_index = torch.argmax(probabilities, dim=-1).item()

    # Get the confidence score for the predicted class
    confidence = probabilities[0][predicted_index].item()

    return {
        "predicted_index": predicted_index,
        "label": LABELS[predicted_index],
        "confidence": round(confidence, 4),
        "all_scores": {
            "NEGATIVE": round(probabilities[0][0].item(), 4),
            "POSITIVE": round(probabilities[0][1].item(), 4)
        }
    }

# ─────────────────────────────────────────────
# STAGE 5 — OUTPUT
# ─────────────────────────────────────────────

def format_output(result: dict, model_version: str = "1.0.0") -> dict:
    """
    Package the result into a structured API response.
    """
    return {
        "model_name": "sentiment-classifier",
        "model_version": model_version,
        "outputs": [
            {
                "name": "sentiment",
                "datatype": "BYTES",
                "data": [result["label"]]
            },
            {
                "name": "confidence",
                "datatype": "FP32",
                "data": [result["confidence"]]
            },
            {
                "name": "all_scores",
                "datatype": "OBJECT",
                "data": [result["all_scores"]]
            }
        ]
    }

# ─────────────────────────────────────────────
# FULL PIPELINE — Orchestrate all stages
# ─────────────────────────────────────────────

def run_inference_pipeline(raw_text: str) -> dict:
    """
    Full end-to-end inference: raw input → structured output.
    """
    # Stage 1: Receive and validate input
    validated_input = receive_input(raw_text)

    # Stage 2: Preprocess
    encoded = preprocess(validated_input)

    # Stage 3: Run model
    logits = run_model(encoded)

    # Stage 4: Postprocess
    result = postprocess(logits)

    # Stage 5: Format output
    response = format_output(result)

    return response


# ─────────────────────────────────────────────
# TEST IT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    test_inputs = [
        "This product is absolutely amazing! Best purchase ever.",
        "Terrible experience. The item broke after one day.",
        "It's okay, nothing special but does the job."
    ]

    for text in test_inputs:
        print(f"\nInput: {text}")
        response = run_inference_pipeline(text)
        outputs = response["outputs"]
        print(f"Sentiment: {outputs[0]['data'][0]}")
        print(f"Confidence: {outputs[1]['data'][0]:.1%}")
        print(f"All Scores: {outputs[2]['data'][0]}")
```

### Expected Output:

```
Input: This product is absolutely amazing! Best purchase ever.
Sentiment: POSITIVE
Confidence: 99.9%
All Scores: {'NEGATIVE': 0.0009, 'POSITIVE': 0.9991}

Input: Terrible experience. The item broke after one day.
Sentiment: NEGATIVE
Confidence: 99.8%
All Scores: {'NEGATIVE': 0.9978, 'POSITIVE': 0.0022}

Input: It's okay, nothing special but does the job.
Sentiment: POSITIVE
Confidence: 72.4%
All Scores: {'NEGATIVE': 0.2762, 'POSITIVE': 0.7238}
```

---

## 2.8 The Pipeline as a Data Transformation Chain

Here's a key insight: **an inference pipeline is just a series of data transformations**.

```
string                     →    dict of tensors         →    tensor          →     dict            →    dict
"Amazing product!"         →    {input_ids: [...],      →    [[2.34, -1.1]]  →     {label:         →    {model_name:
                                 attention_mask: [...]}                             POSITIVE,            sentiment...,
                                                                                   confidence:          outputs: [...]}
                                                                                   0.99}
```

Each function takes one data shape and returns another. This is why inference pipelines are easy to **test in isolation** — you can test each stage independently with known inputs and expected outputs.

---

> ### 💡 Pro Tip: Test Each Stage Independently
>
> Don't test your pipeline only end-to-end. Write unit tests for:
> - Your preprocessor (given this raw input, do I get this tensor?)
> - Your postprocessor (given these logits, do I get the right label?)
>
> This makes debugging **infinitely easier**. When something breaks in production, you'll know exactly which stage failed.

---

## 2.9 Error Handling in the Pipeline

Every stage can fail. A production pipeline must handle failures gracefully:

```python
import logging
import time

logger = logging.getLogger(__name__)

def run_inference_pipeline_safe(raw_text: str) -> dict:
    """
    Production-grade pipeline with timing and error handling.
    """
    start_time = time.perf_counter()

    try:
        validated_input = receive_input(raw_text)
    except ValueError as e:
        logger.warning(f"Input validation failed: {e}")
        return {"error": "INVALID_INPUT", "message": str(e), "status": 400}

    try:
        encoded = preprocess(validated_input)
        logits = run_model(encoded)
        result = postprocess(logits)
        response = format_output(result)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        return {"error": "INFERENCE_FAILED", "message": "Internal error", "status": 500}

    # Track how long inference took
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    response["latency_ms"] = round(elapsed_ms, 2)
    logger.info(f"Inference completed in {elapsed_ms:.1f}ms")

    return response
```

---

## 2.10 Synchronous vs. Asynchronous Pipelines

Everything we've built so far is **synchronous** — the caller waits while the pipeline runs.

```
Client sends request → [waits...] → Server returns response
```

For real-time inference (chatbots, fraud detection), this is fine.

But for heavy tasks (video processing, large document analysis), you need **asynchronous inference**:

```
Client sends request → Server says "job accepted, here's your job ID"
Client polls: "is job 1234 done?" → No → "is job 1234 done?" → Yes → fetch result
```

We'll cover async inference deeply in Chapter 12. For now, understand that the *same pipeline stages exist* — the difference is only in *how the caller waits*.

---

## Chapter 2 Summary

| Stage | What Happens | Key Tools |
|---|---|---|
| **Input** | Raw data received and validated | REST/gRPC, JSON schema validation |
| **Preprocessing** | Raw data → model-ready tensors | tokenizers, scalers, image transforms |
| **Model Execution** | Tensors → raw prediction scores | PyTorch, TF, ONNX Runtime |
| **Postprocessing** | Raw scores → meaningful predictions | softmax, NMS, decoding |
| **Output** | Predictions formatted and returned | JSON, V2 Protocol, gRPC |

Key takeaways:

- The pipeline is a **chain of data transformations** — each stage takes one shape of data and produces another
- **Preprocessing and postprocessing are as important as the model itself**
- Save and version your preprocessing artifacts alongside the model
- Handle errors at each stage independently
- Test each stage in isolation

---

> ### 🏁 End of Chapter 2
>
> You now understand the complete anatomy of an inference pipeline. In Chapter 3, we'll explore the three different *modes* of running this pipeline in production: **batch**, **real-time**, and **streaming** — and when to use each one.

---

*Next: **Chapter 3 — Types of Model Deployment: Batch, Real-Time, and Streaming Inference***
