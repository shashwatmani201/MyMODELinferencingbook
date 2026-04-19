# Chapter 4: Deep Dive into MLServer — Architecture, Request Lifecycle, and Model Loading

---

## Introduction

In the previous chapters, we built inference pipelines manually using FastAPI and raw Python. That works — but it means you're writing boilerplate for every model you deploy: HTTP handling, request validation, response formatting, health checks, metrics, and more.

**MLServer solves all of that for you.**

In this chapter, we'll pull MLServer completely apart and understand:

- What MLServer actually is and why it exists
- Its internal architecture and components
- How a request travels through it from arrival to response
- How it discovers, loads, and manages models
- How to configure it for different use cases

By the end of this chapter, you'll understand MLServer deeply enough to debug it, extend it, and make intelligent decisions about how to use it in production.

---

## 4.1 What Is MLServer?

MLServer is an **open-source Python inference server** built by Seldon. Its job is simple:

> Take a trained ML model → Wrap it in a production-ready HTTP/gRPC server → Handle everything else automatically

Think of it this way: if your model is a chef, MLServer is the entire restaurant infrastructure — the building, the waitstaff, the ordering system, the kitchen management. The chef just cooks.

```
Without MLServer:                    With MLServer:
─────────────────                    ─────────────────
You write:                           You write:
  - HTTP server                        - Model class (predict logic only)
  - Request parsing
  - Input validation                 MLServer handles:
  - Response formatting                - HTTP + gRPC server
  - Health endpoints                   - Request parsing
  - Metrics collection                 - Input validation
  - Model loading logic                - Response formatting
  - Error handling                     - Health endpoints
  - Protocol compliance                - Metrics (Prometheus)
                                       - Model loading
                                       - Error handling
                                       - V2 Protocol compliance
```

### Key Facts About MLServer

- **Language**: Python
- **Protocols**: REST (HTTP/1.1) + gRPC
- **Standard**: Implements the KServe V2 Inference Protocol
- **Model Runtimes**: scikit-learn, XGBoost, LightGBM, PyTorch, ONNX, HuggingFace, custom
- **Used by**: Seldon Core, KServe (Kubernetes-native ML serving)
- **License**: Apache 2.0 (fully open source)

---

> ### 📘 Beginner Note: What Is the V2 Inference Protocol?
>
> The V2 Inference Protocol (also called the KServe Inference Protocol) is a **standard API contract** for ML model servers. It defines exactly what URLs to use, what JSON format requests and responses should follow, and how to describe model metadata.
>
> Why does this matter? Because if all ML servers speak the same protocol, you can switch from MLServer to Triton to TorchServe without changing your client code. It's like how all USB-C chargers work with any USB-C device — the standard makes everything interoperable.

---

## 4.2 MLServer Architecture

Let's look at MLServer's internal architecture. Understanding this diagram will help you reason about performance, debugging, and configuration.

```
┌─────────────────────────────────────────────────────────────────────┐
│                          MLSERVER PROCESS                            │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                      ENTRY POINTS                            │   │
│  │                                                              │   │
│  │   ┌─────────────────────┐   ┌──────────────────────────┐    │   │
│  │   │    REST Server      │   │      gRPC Server         │    │   │
│  │   │  (uvicorn + starlette)  │  (grpcio)                │    │   │
│  │   │  Default: port 8080 │   │  Default: port 8081      │    │   │
│  │   └──────────┬──────────┘   └────────────┬─────────────┘    │   │
│  └──────────────┼──────────────────────────-┼──────────────────┘   │
│                 │                            │                       │
│  ┌──────────────▼────────────────────────────▼──────────────────┐   │
│  │                     REQUEST HANDLER                           │   │
│  │   - Route matching (/v2/models/{name}/infer)                 │   │
│  │   - Request deserialization                                  │   │
│  │   - Input validation                                         │   │
│  │   - Response serialization                                   │   │
│  └──────────────────────────────┬───────────────────────────────┘   │
│                                 │                                    │
│  ┌──────────────────────────────▼───────────────────────────────┐   │
│  │                      MODEL REGISTRY                           │   │
│  │   - Tracks all loaded models                                 │   │
│  │   - Routes requests to correct model                         │   │
│  │   - Handles model versions                                   │   │
│  └──────────────────────────────┬───────────────────────────────┘   │
│                                 │                                    │
│  ┌──────────────────────────────▼───────────────────────────────┐   │
│  │                      MODEL RUNTIME                            │   │
│  │                                                              │   │
│  │   ┌─────────────┐  ┌─────────────┐  ┌──────────────────┐   │   │
│  │   │  SKLearn    │  │   XGBoost   │  │  Custom Runtime  │   │   │
│  │   │  Runtime    │  │   Runtime   │  │  (your code)     │   │   │
│  │   └─────────────┘  └─────────────┘  └──────────────────┘   │   │
│  │                                                              │   │
│  │   ┌─────────────┐  ┌─────────────┐  ┌──────────────────┐   │   │
│  │   │    ONNX     │  │  HuggingFace│  │    LightGBM      │   │   │
│  │   │  Runtime    │  │   Runtime   │  │    Runtime       │   │   │
│  │   └─────────────┘  └─────────────┘  └──────────────────┘   │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### The Four Core Components

#### 1. Entry Points (REST + gRPC Servers)
MLServer runs two servers simultaneously:
- **REST server** on port `8080` — handles JSON HTTP requests
- **gRPC server** on port `8081` — handles binary protocol requests (faster for large tensors)

Both speak the same V2 Inference Protocol. Clients choose whichever transport suits them.

#### 2. Request Handler
This is the middleware layer that:
- Matches incoming URLs to the right operation
- Deserializes the request body (JSON → Python objects)
- Validates that inputs match the model's expected format
- Serializes the response back to JSON (or protobuf for gRPC)

#### 3. Model Registry
A dictionary-like store that tracks every loaded model by name and version. When a request arrives for `model_name=sentiment-classifier`, the registry finds the right runtime and dispatches the request to it.

#### 4. Model Runtime
The actual model-execution layer. Each runtime knows how to:
- Load a specific type of model from disk
- Run inference using that model's framework
- Handle the framework's specific input/output formats

MLServer ships with built-in runtimes for popular frameworks. You can also write your own.

---

## 4.3 The V2 Inference Protocol — URL Structure

MLServer exposes a fixed set of URLs following the V2 standard:

```
GET  /v2                                      → Server info
GET  /v2/health/live                          → Is server alive?
GET  /v2/health/ready                         → Is server ready for requests?
GET  /v2/models/{model_name}                  → Model metadata
GET  /v2/models/{model_name}/versions/{ver}   → Specific version metadata
POST /v2/models/{model_name}/infer            → Run inference
POST /v2/models/{model_name}/versions/{ver}/infer → Run inference on specific version
```

You don't write any of these routes — MLServer generates them all automatically from your model configuration.

---

## 4.4 Request Lifecycle — Step by Step

Let's trace exactly what happens when a request arrives at MLServer.

```
CLIENT                          MLSERVER
  │                                │
  │  POST /v2/models/mymodel/infer │
  │  {"inputs": [...]}             │
  │ ─────────────────────────────▶ │
  │                                │  Step 1: Uvicorn receives HTTP request
  │                                │  Step 2: Starlette routes to handler
  │                                │  Step 3: JSON body deserialized →
  │                                │          InferenceRequest object
  │                                │  Step 4: Input shapes/dtypes validated
  │                                │  Step 5: Model Registry looks up "mymodel"
  │                                │  Step 6: Runtime.predict() called
  │                                │  Step 7: Model forward pass runs
  │                                │  Step 8: Output wrapped in
  │                                │          InferenceResponse object
  │                                │  Step 9: Serialized back to JSON
  │  {"outputs": [...]}            │
  │ ◀───────────────────────────── │
  │                                │
```

Let's look at each step in detail.

### Step 1-2: HTTP Reception and Routing

MLServer uses **Uvicorn** (an ASGI server) underneath Starlette (a lightweight async web framework). When a POST request arrives at `/v2/models/mymodel/infer`, Starlette's router matches it to the inference handler function.

### Step 3: Deserialization

The raw JSON body is parsed into an `InferenceRequest` object — a Python dataclass that MLServer defines:

```python
# This is MLServer's internal InferenceRequest structure (simplified)

from mlserver.types import InferenceRequest, RequestInput

# What arrives over the wire:
raw_json = {
    "inputs": [
        {
            "name": "text_input",
            "shape": [1],
            "datatype": "BYTES",
            "data": ["I love this product!"]
        }
    ]
}

# What MLServer creates from it:
request = InferenceRequest(
    inputs=[
        RequestInput(
            name="text_input",
            shape=[1],
            datatype="BYTES",
            data=["I love this product!"]
        )
    ]
)
```

### Step 4: Validation

MLServer checks:
- Are all required fields present?
- Do `shape` and `data` dimensions match?
- Is `datatype` a valid V2 type? (`FP32`, `INT64`, `BYTES`, etc.)
- Does the model exist?

If validation fails, MLServer returns a `400 Bad Request` with a clear error message — before your model code ever runs.

### Step 5: Model Registry Lookup

```python
# Internally, something like this happens:
model = model_registry.get("mymodel", version=None)  # None = latest version
if model is None:
    raise ModelNotFound("mymodel")
```

### Step 6-7: Runtime Execution

The resolved runtime's `predict()` method is called with the `InferenceRequest`. Your model code runs here — this is the only part you write.

### Step 8-9: Response Building and Serialization

The output from your `predict()` is wrapped in an `InferenceResponse` object and serialized back to JSON:

```python
# MLServer's InferenceResponse structure (simplified)
response = InferenceResponse(
    model_name="mymodel",
    outputs=[
        ResponseOutput(
            name="sentiment",
            shape=[1],
            datatype="BYTES",
            data=["POSITIVE"]
        )
    ]
)
# → serialized to JSON and returned to client
```

---

## 4.5 How MLServer Loads Models

This is one of the most important things to understand about MLServer. Model loading is **separate from server startup** — and it's controlled by configuration files.

### The Model Repository Pattern

MLServer uses a **model repository** — a folder on disk where each subfolder is one model:

```
models/
├── sentiment-classifier/
│   ├── model-settings.json        ← tells MLServer about this model
│   └── model.pkl                  ← the actual model artifact
│
├── fraud-detector/
│   ├── model-settings.json
│   └── model.joblib
│
└── image-classifier/
    ├── model-settings.json
    └── model.onnx
```

MLServer scans this folder at startup and loads every model it finds.

### The `model-settings.json` File

Every model needs a `model-settings.json` that tells MLServer:
- What is this model's name?
- Which runtime should load it?
- What version is it?
- Any special configuration?

```json
{
    "name": "sentiment-classifier",
    "version": "v1.0.0",
    "implementation": "mlserver_sklearn.SKLearnModel",
    "parameters": {
        "uri": "./model.pkl"
    }
}
```

Let's break down each field:

| Field | Purpose | Example |
|---|---|---|
| `name` | Model name used in API URLs | `"sentiment-classifier"` |
| `version` | Version string | `"v1.0.0"` |
| `implementation` | Which runtime class to use | `"mlserver_sklearn.SKLearnModel"` |
| `parameters.uri` | Path to the model artifact | `"./model.pkl"` |

### Available Built-in Runtimes

| Framework | Implementation String |
|---|---|
| scikit-learn | `mlserver_sklearn.SKLearnModel` |
| XGBoost | `mlserver_xgboost.XGBoostModel` |
| LightGBM | `mlserver_lightgbm.LightGBMModel` |
| ONNX | `mlserver_onnx.ONNXModel` |
| HuggingFace | `mlserver_huggingface.HuggingFaceRuntime` |
| Custom Python | Your own class (covered in Chapter 5) |

### The `settings.json` File (Server-Level Config)

Alongside the model repository, MLServer reads a server-level `settings.json`:

```json
{
    "http_port": 8080,
    "grpc_port": 8081,
    "metrics_port": 8082,
    "models_dir": "./models",
    "debug": false,
    "workers": 1
}
```

| Setting | Purpose | Default |
|---|---|---|
| `http_port` | REST API port | `8080` |
| `grpc_port` | gRPC port | `8081` |
| `metrics_port` | Prometheus metrics port | `8082` |
| `models_dir` | Where to look for models | `"."` |
| `debug` | Enable debug logging | `false` |
| `workers` | Number of async workers | `1` |

---

## 4.6 MLServer's Custom Runtime System

The most powerful feature of MLServer is the ability to write **custom runtimes** — Python classes that define exactly how your model loads and runs inference.

This is how you handle:
- Models with custom preprocessing/postprocessing
- Frameworks without a built-in runtime
- Complex multi-model pipelines

### The Runtime Interface

Every MLServer runtime inherits from `MLModel` and implements two methods:

```python
from mlserver import MLModel
from mlserver.types import InferenceRequest, InferenceResponse

class MyCustomRuntime(MLModel):

    async def load(self) -> bool:
        """
        Called ONCE when the model is loaded at startup.
        Load your model, preprocessors, and any resources here.
        Return True if loading succeeded.
        """
        ...
        return True

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        """
        Called for EVERY inference request.
        Extract inputs, run model, return outputs.
        """
        ...
```

That's the entire interface. Two methods. MLServer handles everything else.

### Why `async`?

MLServer is built on Python's `asyncio` — an asynchronous runtime. The `async` keyword means these functions can be paused and resumed without blocking other requests. This allows MLServer to handle many concurrent requests efficiently on a single Python process.

---

> ### 📘 Beginner Note: async/await in Plain English
>
> Imagine a waiter at a restaurant. A **synchronous** waiter takes one order, goes to the kitchen, waits for the food, brings it back, *then* takes the next order. Every other customer waits.
>
> An **asynchronous** waiter takes an order, submits it to the kitchen, then immediately goes to take the next table's order. When the kitchen calls "order up!", they deliver it. Multiple customers are served "simultaneously" by one waiter.
>
> `async def predict(...)` tells Python: "this function might wait for things (I/O, GPU computation) — while it's waiting, go handle other requests."

---

## 4.7 MLServer Data Types

MLServer uses the V2 Protocol's standard data types. Knowing these is essential for writing correct `model-settings.json` and client code.

| V2 Datatype | Python / NumPy Equivalent | Description |
|---|---|---|
| `BOOL` | `bool`, `np.bool_` | Boolean true/false |
| `UINT8` | `np.uint8` | Unsigned 8-bit integer |
| `UINT16` | `np.uint16` | Unsigned 16-bit integer |
| `UINT32` | `np.uint32` | Unsigned 32-bit integer |
| `UINT64` | `np.uint64` | Unsigned 64-bit integer |
| `INT8` | `np.int8` | Signed 8-bit integer |
| `INT16` | `np.int16` | Signed 16-bit integer |
| `INT32` | `np.int32` | Signed 32-bit integer |
| `INT64` | `np.int64` | Signed 64-bit integer |
| `FP16` | `np.float16` | 16-bit float (half precision) |
| `FP32` | `np.float32` | 32-bit float (single precision) |
| `FP64` | `np.float64` | 64-bit float (double precision) |
| `BYTES` | `bytes`, `str` | Raw bytes or strings |

---

## 4.8 MLServer Metrics (Built-In Observability)

One of MLServer's most valuable features is **automatic Prometheus metrics** — no extra code required.

As soon as you start MLServer, it exposes metrics at `http://localhost:8082/metrics`:

```
# HELP mlserver_requests_total Total number of inference requests
mlserver_requests_total{model="sentiment-classifier",version="v1"} 1423.0

# HELP mlserver_request_duration_seconds Inference request duration
mlserver_request_duration_seconds_bucket{le="0.005"} 1201.0
mlserver_request_duration_seconds_bucket{le="0.01"}  1389.0
mlserver_request_duration_seconds_bucket{le="0.025"} 1421.0
mlserver_request_duration_seconds_sum 4.231
mlserver_request_duration_seconds_count 1423.0

# HELP mlserver_errors_total Total number of inference errors
mlserver_errors_total{model="sentiment-classifier"} 2.0
```

These metrics feed directly into Grafana dashboards for production monitoring. We'll use these in Chapter 11.

---

## 4.9 MLServer vs. Writing Your Own Server

Let's be concrete about why you'd choose MLServer over rolling your own FastAPI server:

| Feature | DIY FastAPI | MLServer |
|---|---|---|
| **REST API** | You write it | Auto-generated |
| **gRPC** | You write it (complex) | Built-in |
| **Input validation** | You write it | Built-in |
| **Health endpoints** | You write it | Built-in |
| **Prometheus metrics** | You write it | Built-in |
| **Model versioning** | You build it | Built-in |
| **Multi-model serving** | Complex routing code | Built-in |
| **Protocol compliance** | Manual | V2 standard |
| **Model hot-reload** | Very hard | Supported |

The more models you serve, the more MLServer pays off.

---

> ### 💡 Pro Tip: Use DIY for Prototypes, MLServer for Production
>
> For a quick internal tool or prototype, a simple FastAPI server is faster to stand up. For anything that needs to scale, support multiple models, be monitored, or interoperate with Kubernetes/KServe — use MLServer. It's the right tool at production scale.

---

## 4.10 MLServer in the Broader Ecosystem

MLServer doesn't exist in isolation. Here's how it fits into the wider ML infrastructure landscape:

```
┌──────────────────────────────────────────────────────┐
│                  PRODUCTION ML PLATFORM               │
│                                                      │
│  ┌──────────────────────────────────────────────┐   │
│  │          Seldon Core / KServe                │   │
│  │  (Kubernetes operator for ML serving)        │   │
│  │                                              │   │
│  │   ┌────────────────────────────────────┐    │   │
│  │   │           MLServer                 │    │   │
│  │   │   (inference server — this book)   │    │   │
│  │   └────────────────────────────────────┘    │   │
│  └──────────────────────────────────────────────┘   │
│                                                      │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────┐  │
│  │   MLflow    │  │  Prometheus  │  │  Grafana   │  │
│  │  (tracking) │  │  (metrics)   │  │ (dashboards│  │
│  └─────────────┘  └──────────────┘  └────────────┘  │
└──────────────────────────────────────────────────────┘
```

- **Seldon Core / KServe**: Kubernetes operators that manage MLServer deployments at scale — auto-scaling, canary deployments, A/B testing
- **MLflow**: Tracks experiments, versions models, and can push models directly to MLServer
- **Prometheus + Grafana**: Consume MLServer's metrics for dashboards and alerting

---

## 4.11 Installation

Let's get MLServer installed and verify it works.

```bash
# Create a virtual environment (recommended)
python -m venv mlserver-env
source mlserver-env/bin/activate          # Linux/Mac
# OR: mlserver-env\Scripts\activate       # Windows

# Install MLServer core
pip install mlserver

# Install runtimes you need (install only what you use)
pip install mlserver-sklearn              # scikit-learn
pip install mlserver-xgboost             # XGBoost
pip install mlserver-lightgbm            # LightGBM
pip install mlserver-huggingface         # HuggingFace Transformers
pip install mlserver-alibi-explain       # Explainability

# Verify installation
mlserver --version
# mlserver, version 1.6.x
```

### Verify the Install

```python
# verify_mlserver.py
import mlserver
from mlserver import MLModel
from mlserver.types import InferenceRequest, InferenceResponse

print(f"MLServer version: {mlserver.__version__}")
print("MLModel class:", MLModel)
print("InferenceRequest:", InferenceRequest)
print("InferenceResponse:", InferenceResponse)
print("\nAll imports successful! MLServer is ready.")
```

```bash
python verify_mlserver.py

# MLServer version: 1.6.1
# MLModel class: <class 'mlserver.model.MLModel'>
# InferenceRequest: <class 'mlserver.types.InferenceRequest'>
# InferenceResponse: <class 'mlserver.types.InferenceResponse'>
#
# All imports successful! MLServer is ready.
```

---

## 4.12 A Minimal MLServer Example (Preview)

Before the full hands-on chapter, let's see the absolute minimum code to get MLServer running. This preview gives you the "shape" of what we'll build in Chapter 5.

### File Structure

```
my-first-model/
├── settings.json             ← server config
├── model-settings.json       ← model config
└── my_model.py               ← your model code
```

### `settings.json`

```json
{
    "http_port": 8080,
    "grpc_port": 8081
}
```

### `model-settings.json`

```json
{
    "name": "hello-model",
    "implementation": "my_model.HelloModel"
}
```

### `my_model.py`

```python
from mlserver import MLModel
from mlserver.types import InferenceRequest, InferenceResponse, ResponseOutput

class HelloModel(MLModel):

    async def load(self) -> bool:
        # Nothing to load for this toy model
        print("HelloModel loaded successfully!")
        return True

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        # Extract the input text
        input_data = payload.inputs[0].data[0]

        # "Predict" — just echo back with a greeting
        result = f"Hello! You sent: {input_data}"

        return InferenceResponse(
            model_name=self.name,
            outputs=[
                ResponseOutput(
                    name="greeting",
                    shape=[1],
                    datatype="BYTES",
                    data=[result]
                )
            ]
        )
```

### Start the Server

```bash
cd my-first-model
mlserver start .
```

```
INFO:     MLServer starting on http://0.0.0.0:8080
INFO:     gRPC server starting on 0.0.0.0:8081
INFO:     Loaded model 'hello-model' successfully
INFO:     Application startup complete.
```

### Send a Request

```bash
curl -X POST http://localhost:8080/v2/models/hello-model/infer \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [{
      "name": "text",
      "shape": [1],
      "datatype": "BYTES",
      "data": ["world"]
    }]
  }'
```

```json
{
  "model_name": "hello-model",
  "outputs": [
    {
      "name": "greeting",
      "shape": [1],
      "datatype": "BYTES",
      "data": ["Hello! You sent: world"]
    }
  ]
}
```

That's MLServer in its simplest form. In Chapter 5, we'll build a real model with this foundation.

---

## Chapter 4 Summary

| Concept | Key Takeaway |
|---|---|
| **What is MLServer** | Production inference server that wraps your model in a complete HTTP/gRPC API |
| **Architecture** | Entry Points → Request Handler → Model Registry → Model Runtime |
| **Request lifecycle** | Receive → Deserialize → Validate → Dispatch → Execute → Serialize → Return |
| **Model loading** | Controlled by `model-settings.json` files in a model repository folder |
| **Custom runtimes** | Inherit `MLModel`, implement `load()` and `predict()` |
| **V2 Protocol** | Standard URLs and JSON format — makes everything interoperable |
| **Built-in features** | Health endpoints, Prometheus metrics, gRPC, model versioning — all automatic |
| **Installation** | `pip install mlserver` + runtime-specific packages |

Key Takeaways:

- MLServer eliminates boilerplate — you only write model logic
- The `model-settings.json` file is the bridge between your model file and MLServer
- Every model is a Python class with `load()` and `predict()` methods
- MLServer is the foundation of Seldon Core and KServe — learning it means learning production ML serving
- The V2 Inference Protocol makes your server interoperable with any standard ML client

---

> ### 🏁 End of Chapter 4
>
> You now understand MLServer deeply — its architecture, how it processes requests, and how it loads models. In **Chapter 5**, we put all of this into practice with a complete hands-on notebook: building a real classifier, writing the MLServer runtime, starting the server, and testing it with live API calls.

---

*Next: **Chapter 5 — Hands-On Notebook: Build, Serve, and Query a Real Model with MLServer***
