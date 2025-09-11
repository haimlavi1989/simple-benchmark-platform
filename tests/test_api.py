import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_root_endpoint():
    """Test the root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "AI Model Benchmarking Platform API" in data["message"]
    assert data["version"] == "1.0.0"

def test_health_check():
    """Test the health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data

def test_model_types_endpoint():
    """Test the model types endpoint"""
    response = client.get("/model-types")
    assert response.status_code == 200
    model_types = response.json()
    assert "sentiment-analysis" in model_types
    assert "text-generation" in model_types
    assert "question-answering" in model_types

def test_examples_endpoint():
    """Test the examples endpoint for Red Hat use cases"""
    response = client.get("/examples")
    assert response.status_code == 200
    examples = response.json()
    assert "sentiment_analysis" in examples
    assert "text_generation" in examples
    assert "question_answering" in examples
    assert "text_classification" in examples

def test_stats_endpoint():
    """Test the platform statistics endpoint"""
    response = client.get("/stats")
    assert response.status_code == 200
    stats = response.json()
    assert "total_benchmarks" in stats
    assert "unique_models" in stats
    assert "success_rate" in stats

def test_models_endpoint():
    """Test the models listing endpoint"""
    response = client.get("/models")
    assert response.status_code == 200
    # Should return empty list or list of strings
    models = response.json()
    assert isinstance(models, list)

def test_benchmarks_endpoint():
    """Test the benchmarks listing endpoint"""
    response = client.get("/benchmarks")
    assert response.status_code == 200
    benchmarks = response.json()
    assert isinstance(benchmarks, list)

def test_benchmark_endpoint_invalid_request():
    """Test the benchmark endpoint with invalid request"""
    invalid_request = {
        "text": "Test text",
        "model_type": "invalid-type",  # Invalid model type
        "model_name": "test-model"
    }
    
    response = client.post("/benchmark", json=invalid_request)
    assert response.status_code == 422  # Validation error

def test_benchmark_batch_endpoint_invalid_request():
    """Test the batch benchmark endpoint with invalid request"""
    invalid_request = [
        {
            "text": "Test text",
            "model_type": "invalid-type",  # Invalid model type
            "model_name": "test-model"
        }
    ]
    
    response = client.post("/benchmark/batch", json=invalid_request)
    assert response.status_code == 422  # Validation error

def test_compare_endpoint_missing_params():
    """Test the compare endpoint with missing parameters"""
    response = client.post("/compare")
    assert response.status_code == 422  # Missing required query parameters