# AI Model Benchmarking Platform

**Red Hat Internal Tool for AI Model Performance Evaluation and Comparison**

## 🎯 Purpose

This platform helps Red Hat development teams evaluate and compare AI models before integrating them into company products. It provides objective data for technical decisions by measuring performance, resource usage, quality metrics, and costs.

## 🏗️ Architecture

```
AI Model Benchmarking Platform
├── app/
│   ├── main.py         # FastAPI REST API with 12+ endpoints
│   ├── models.py       # Pydantic data models for AI benchmarking
│   ├── benchmark.py    # AI benchmark runner with resource monitoring
│   ├── comparison.py   # Model comparison engine with recommendations
│   └── database.py     # Database operations (SQLite/PostgreSQL)
├── tests/
│   ├── test_api.py             # Legacy API tests
│   └── test_ai_benchmarks.py   # Comprehensive AI benchmark tests
├── Dockerfile          # Optimized for ML workloads with GPU support
├── docker-compose.yml  # Multi-service setup with monitoring stack
├── requirements.txt    # AI/ML dependencies (PyTorch, Transformers, etc.)
└── README.md
```

## 📊 What It Measures

### 1. Performance Metrics
- **Latency**: Response time in seconds  
- **Throughput**: Requests/tokens per second
- **Memory Usage**: RAM consumption in MB
- **Model Size**: Model footprint in MB
- **Load Time**: Model initialization time

### 2. Resource Utilization
- **CPU Usage**: Real-time processor utilization
- **GPU Usage**: Graphics card utilization (if available)
- **Disk I/O**: Read/write activity in MB/s
- **Network I/O**: Network traffic in MB/s
- **Memory Peak/Average**: Detailed memory profiling

### 3. Quality Metrics
- **Confidence Score**: Model's confidence in predictions
- **Response Relevance**: Output relevance to input
- **Coherence**: Logical consistency
- **Safety Score**: Content safety assessment

### 4. Cost Analysis
- **Resource-based Estimation**: Based on actual usage
- **GPU Cost**: Additional GPU computation costs
- **Time-based Pricing**: Duration-based cost calculation

## 🚀 Quick Start

### Development Setup
```bash
cd simple-benchmark-platform
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**API Documentation**: http://localhost:8000/docs

### Docker Setup
```bash
# Basic development
docker-compose up --build

# Production with PostgreSQL
docker-compose --profile production up -d

# With monitoring (Grafana + Prometheus)
docker-compose --profile monitoring up -d
```

## 📡 API Examples

### Run Sentiment Analysis Benchmark
```bash
curl -X POST "http://localhost:8000/benchmark" \
-H "Content-Type: application/json" \
-d '{
    "text": "I love Red Hat OpenShift, it makes deployments so easy!",
    "model_type": "sentiment-analysis", 
    "model_name": "distilbert-base-uncased-finetuned-sst-2-english",
    "test_name": "customer_feedback_test",
    "iterations": 3
}'
```

### Compare Two Models
```bash
curl -X POST "http://localhost:8000/compare?model1=gpt2&model2=distilbert&task=sentiment-analysis"
```

### Get Model Leaderboard
```bash
curl "http://localhost:8000/leaderboard/sentiment-analysis?metric=latency&limit=10"
```

### Batch Model Testing
```bash
curl -X POST "http://localhost:8000/benchmark/batch" \
-H "Content-Type: application/json" \
-d '[
    {
        "text": "Test text for comparison",
        "model_type": "sentiment-analysis",
        "model_name": "distilbert-base-uncased-finetuned-sst-2-english",
        "test_name": "batch_comparison_1"
    },
    {
        "text": "Test text for comparison", 
        "model_type": "sentiment-analysis",
        "model_name": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "test_name": "batch_comparison_2"
    }
]'
```

## 🎯 Red Hat Use Cases

### 1. **Product Feedback Analysis**
Compare sentiment analysis models for processing customer feedback on Red Hat products.

### 2. **Documentation AI Assistant**
Evaluate text generation models for automated documentation and help content.

### 3. **Code Analysis & Security**
Benchmark models for code review, vulnerability detection, and security scanning.

### 4. **Customer Support Automation**
Test question-answering models for automated customer support responses.

### 5. **Content Moderation**
Evaluate text classification models for community forum moderation.

## 📊 Example Results

When you run a benchmark, you get comprehensive metrics:

```json
{
  "benchmark_id": 123,
  "status": "completed", 
  "model_name": "distilbert-base-uncased-finetuned-sst-2-english",
  "results": {
    "performance_metrics": {
      "latency": 0.123,
      "throughput": 8.13,
      "memory_usage": 245.6,
      "model_size": 267.8,
      "load_time": 2.45,
      "inference_time": 0.123,
      "total_time": 2.573
    },
    "resource_utilization": {
      "cpu_usage": 45.2,
      "gpu_usage": null,
      "disk_io": 12.3,
      "network_io": 5.7,
      "memory_peak": 267.8,
      "memory_average": 245.6
    },
    "quality_metrics": {
      "confidence_score": 0.9998,
      "response_relevance": 0.95,
      "coherence": 0.92,
      "safety_score": 0.98,
      "output_length": 3,
      "input_length": 8
    },
    "cost_estimate": 0.001234
  }
}
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Test specific components
pytest tests/test_ai_benchmarks.py::TestAIBenchmarkRunner -v

# Test coverage
pytest --cov=app tests/
```

## 🛠️ Supported Model Types

- `sentiment-analysis` - Analyze text sentiment
- `text-generation` - Generate text continuations  
- `question-answering` - Answer questions with context
- `text-classification` - Classify text into categories
- `summarization` - Summarize long texts
- `translation` - Translate between languages
- `feature-extraction` - Extract embeddings

## 🔒 Security & Production

- **Security**: Non-root containers, input validation, resource limits
- **Scalability**: Multi-worker deployment, load balancing with Nginx
- **Monitoring**: Prometheus metrics, Grafana dashboards
- **Database**: SQLite (development) or PostgreSQL (production)
- **Caching**: Redis for advanced caching (optional)

## 📈 Key Features

✅ **Comprehensive Metrics**: Performance, resource usage, quality, and cost analysis  
✅ **Model Comparison**: Side-by-side comparison with intelligent recommendations  
✅ **Batch Processing**: Test multiple models simultaneously  
✅ **Real-time Monitoring**: CPU, GPU, memory, and I/O tracking during execution  
✅ **Database Storage**: Persistent results with search and filtering capabilities  
✅ **Docker Support**: Easy deployment with full monitoring stack  
✅ **Extensive Testing**: Unit, integration, and end-to-end test coverage  
✅ **Red Hat Optimized**: Tailored for internal development workflows  

## 🚀 Available API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API status and information |
| `/health` | GET | Health check with database connectivity |
| `/benchmark` | POST | Run single AI model benchmark |
| `/benchmark/{id}` | GET | Get specific benchmark result |
| `/benchmarks` | GET | List benchmarks with filtering |
| `/benchmark/batch` | POST | Run multiple benchmarks |
| `/compare` | POST | Compare two models |
| `/leaderboard/{task}` | GET | Get model leaderboard |
| `/models` | GET | List all benchmarked models |
| `/model-types` | GET | List supported model types |
| `/stats` | GET | Platform usage statistics |
| `/examples` | GET | Example requests for Red Hat use cases |

## 💼 Business Value for Red Hat

### **Objective Decision Making**
- Compare models on performance vs quality vs cost trade-offs
- Data-driven recommendations instead of subjective choices
- Standardized evaluation across all development teams

### **Resource Optimization** 
- Identify models that fit within infrastructure constraints
- Optimize deployment costs through informed model selection
- Monitor resource usage patterns for capacity planning

### **Risk Mitigation**
- Test model safety and content appropriateness
- Evaluate model reliability through multiple iterations
- Assess quality metrics before production deployment

### **Development Efficiency**
- Automated benchmarking reduces manual testing time
- Batch processing enables rapid model comparison
- Historical data helps track model performance over time

---

**Built with ❤️ for Red Hat Development Teams** 🎩