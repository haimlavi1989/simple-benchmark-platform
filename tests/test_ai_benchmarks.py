"""
Comprehensive tests for AI Model Benchmarking Platform
Tests all major functionality including benchmarking, comparison, and database operations
"""

import pytest
import asyncio
from datetime import datetime
from unittest.mock import Mock, patch, AsyncMock
from fastapi.testclient import TestClient

from app.main import app
from app.models import (
    AIBenchmarkRequest, ModelType, PerformanceMetrics,
    ResourceUtilization, QualityMetrics
)
from app.benchmark import AIBenchmarkRunner, ResourceMonitor
from app.comparison import ModelComparator
from app.database import DatabaseManager

client = TestClient(app)

class TestAIBenchmarkAPI:
    """Test the main API endpoints"""
    
    def test_root_endpoint(self):
        """Test the root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "AI Model Benchmarking Platform API" in data["message"]
        assert data["version"] == "1.0.0"
    
    def test_health_check(self):
        """Test the health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
    
    def test_model_types_endpoint(self):
        """Test the model types listing endpoint"""
        response = client.get("/model-types")
        assert response.status_code == 200
        model_types = response.json()
        assert "sentiment-analysis" in model_types
        assert "text-generation" in model_types
        assert "question-answering" in model_types
    
    def test_examples_endpoint(self):
        """Test the examples endpoint"""
        response = client.get("/examples")
        assert response.status_code == 200
        examples = response.json()
        assert "sentiment_analysis" in examples
        assert "text_generation" in examples
        assert "question_answering" in examples
    
    @patch('app.main.benchmark_runner.run_ai_benchmark')
    async def test_benchmark_endpoint_success(self, mock_run_benchmark):
        """Test successful benchmark creation"""
        # Mock successful benchmark result
        mock_result = Mock()
        mock_result.benchmark_id = 1
        mock_result.success = True
        mock_result.test_name = "test"
        mock_result.model_name = "test-model"
        mock_result.model_type = ModelType.SENTIMENT_ANALYSIS
        mock_result.error_message = None
        mock_result.performance_metrics = Mock()
        mock_result.performance_metrics.dict.return_value = {"latency": 0.1}
        mock_result.resource_utilization = Mock()
        mock_result.resource_utilization.dict.return_value = {"cpu_usage": 50}
        mock_result.quality_metrics = Mock()
        mock_result.quality_metrics.dict.return_value = {"confidence_score": 0.9}
        mock_result.cost_estimate = 0.001
        mock_result.timestamp = datetime.now()
        
        mock_run_benchmark.return_value = mock_result
        
        benchmark_request = {
            "text": "Test text",
            "model_type": "sentiment-analysis",
            "model_name": "test-model",
            "test_name": "api_test"
        }
        
        response = client.post("/benchmark", json=benchmark_request)
        assert response.status_code == 200
        
        data = response.json()
        assert data["benchmark_id"] == 1
        assert data["status"] == "completed"
        assert data["success"] is True
    
    def test_benchmark_endpoint_invalid_request(self):
        """Test benchmark endpoint with invalid request"""
        invalid_request = {
            "text": "Test text",
            "model_type": "invalid-type",  # Invalid model type
            "model_name": "test-model"
        }
        
        response = client.post("/benchmark", json=invalid_request)
        assert response.status_code == 422  # Validation error

class TestAIBenchmarkRunner:
    """Test the AI benchmark runner functionality"""
    
    def setUp(self):
        self.runner = AIBenchmarkRunner()
    
    @patch('app.benchmark.TRANSFORMERS_AVAILABLE', True)
    @patch('app.benchmark.pipeline')
    async def test_benchmark_runner_success(self, mock_pipeline):
        """Test successful benchmark run"""
        # Mock the transformers pipeline
        mock_model = Mock()
        mock_model.parameters.return_value = [Mock(numel=lambda: 1000, element_size=lambda: 4)]
        
        mock_pipeline_obj = Mock()
        mock_pipeline_obj.model = mock_model
        mock_pipeline_obj.return_value = [{"label": "POSITIVE", "score": 0.99}]
        mock_pipeline.return_value = mock_pipeline_obj
        
        request = AIBenchmarkRequest(
            text="I love this product!",
            model_type=ModelType.SENTIMENT_ANALYSIS,
            model_name="test-model",
            test_name="test_benchmark"
        )
        
        with patch('app.benchmark.ResourceMonitor') as mock_monitor_class:
            mock_monitor = Mock()
            mock_monitor.stop_monitoring.return_value = ResourceUtilization(
                cpu_usage=50.0, gpu_usage=None, disk_io=10.0,
                network_io=5.0, memory_peak=100.0, memory_average=90.0
            )
            mock_monitor_class.return_value = mock_monitor
            
            result = await self.runner.run_ai_benchmark(request)
            
            assert result.success is True
            assert result.benchmark_id == 1
            assert result.model_name == "test-model"
            assert result.performance_metrics is not None
            assert result.resource_utilization is not None
    
    @patch('app.benchmark.TRANSFORMERS_AVAILABLE', False)
    async def test_benchmark_runner_no_transformers(self):
        """Test benchmark runner when transformers library is not available"""
        request = AIBenchmarkRequest(
            text="Test text",
            model_type=ModelType.SENTIMENT_ANALYSIS,
            model_name="test-model"
        )
        
        result = await self.runner.run_ai_benchmark(request)
        
        assert result.success is False
        assert "Transformers library not available" in result.error_message

class TestResourceMonitor:
    """Test the resource monitoring functionality"""
    
    def test_resource_monitor_initialization(self):
        """Test resource monitor initialization"""
        monitor = ResourceMonitor()
        assert monitor.monitoring is False
        assert monitor.cpu_usage == []
        assert monitor.memory_usage == []
    
    @patch('app.benchmark.psutil')
    def test_resource_monitoring_start_stop(self, mock_psutil):
        """Test starting and stopping resource monitoring"""
        # Mock psutil functions
        mock_psutil.cpu_percent.return_value = 50.0
        mock_psutil.virtual_memory.return_value.used = 1024 * 1024 * 1024  # 1GB
        mock_psutil.disk_io_counters.return_value = Mock(
            read_bytes=1000, write_bytes=2000
        )
        mock_psutil.net_io_counters.return_value = Mock(
            bytes_sent=500, bytes_recv=1500
        )
        
        monitor = ResourceMonitor()
        monitor.start_monitoring()
        
        # Let it run briefly
        import time
        time.sleep(0.2)
        
        result = monitor.stop_monitoring()
        
        assert isinstance(result, ResourceUtilization)
        assert result.memory_peak > 0
        assert result.cpu_usage >= 0

class TestModelComparator:
    """Test the model comparison functionality"""
    
    def setUp(self):
        self.comparator = ModelComparator()
    
    @patch('app.comparison.db.list_benchmarks')
    @patch('app.comparison.db.get_benchmark_result')
    def test_model_comparison(self, mock_get_result, mock_list_benchmarks):
        """Test model comparison functionality"""
        # Mock database responses
        mock_list_benchmarks.return_value = [
            {"id": 1, "model_name": "model1"},
            {"id": 2, "model_name": "model2"}
        ]
        
        # Mock benchmark results
        mock_result1 = Mock()
        mock_result1.success = True
        mock_result1.performance_metrics = Mock()
        mock_result1.performance_metrics.latency = 0.1
        mock_result1.performance_metrics.throughput = 10.0
        mock_result1.performance_metrics.memory_usage = 100.0
        mock_result1.performance_metrics.model_size = 50.0
        mock_result1.resource_utilization = Mock()
        mock_result1.resource_utilization.cpu_usage = 30.0
        mock_result1.resource_utilization.gpu_usage = None
        mock_result1.cost_estimate = 0.001
        mock_result1.quality_metrics = Mock()
        mock_result1.quality_metrics.confidence_score = 0.9
        
        mock_result2 = Mock()
        mock_result2.success = True
        mock_result2.performance_metrics = Mock()
        mock_result2.performance_metrics.latency = 0.2
        mock_result2.performance_metrics.throughput = 8.0
        mock_result2.performance_metrics.memory_usage = 120.0
        mock_result2.performance_metrics.model_size = 60.0
        mock_result2.resource_utilization = Mock()
        mock_result2.resource_utilization.cpu_usage = 40.0
        mock_result2.resource_utilization.gpu_usage = None
        mock_result2.cost_estimate = 0.002
        mock_result2.quality_metrics = Mock()
        mock_result2.quality_metrics.confidence_score = 0.85
        
        mock_get_result.side_effect = [mock_result1, mock_result2]
        
        comparison = self.comparator.compare_models(
            "model1", "model2", "sentiment-analysis"
        )
        
        assert comparison.model1 == "model1"
        assert comparison.model2 == "model2"
        assert comparison.task == "sentiment-analysis"
        assert comparison.comparison_metrics is not None
        assert comparison.winner is not None or comparison.recommendation is not None

class TestDatabaseManager:
    """Test database operations"""
    
    def setUp(self):
        # Use in-memory SQLite for testing
        self.db = DatabaseManager("sqlite:///:memory:")
    
    def test_database_initialization(self):
        """Test database initialization"""
        # Database should be initialized without errors
        assert self.db is not None
    
    def test_benchmark_save_and_retrieve(self):
        """Test saving and retrieving benchmark results"""
        from app.models import AIBenchmarkResult, PerformanceMetrics, ResourceUtilization
        
        # Create test result
        perf_metrics = PerformanceMetrics(
            latency=0.1, throughput=10.0, memory_usage=100.0,
            model_size=50.0, load_time=1.0, inference_time=0.1, total_time=1.1
        )
        
        resource_util = ResourceUtilization(
            cpu_usage=30.0, gpu_usage=None, disk_io=5.0,
            network_io=2.0, memory_peak=120.0, memory_average=100.0
        )
        
        test_result = AIBenchmarkResult(
            benchmark_id=1,
            test_name="test_save",
            model_name="test-model",
            model_type=ModelType.SENTIMENT_ANALYSIS,
            input_text="Test input",
            output_text="Test output",
            timestamp=datetime.now(),
            success=True,
            performance_metrics=perf_metrics,
            resource_utilization=resource_util,
            iterations=1
        )
        
        # Save to database
        saved_id = self.db.save_benchmark_result(test_result)
        assert saved_id > 0
        
        # Retrieve from database
        retrieved_result = self.db.get_benchmark_result(saved_id)
        assert retrieved_result is not None
        assert retrieved_result.test_name == "test_save"
        assert retrieved_result.model_name == "test-model"
        assert retrieved_result.success is True

class TestEndToEndWorkflow:
    """Test complete end-to-end workflows"""
    
    @patch('app.benchmark.TRANSFORMERS_AVAILABLE', True)
    @patch('app.benchmark.pipeline')
    async def test_complete_sentiment_analysis_workflow(self, mock_pipeline):
        """Test complete workflow for sentiment analysis"""
        # Mock the pipeline
        mock_model = Mock()
        mock_model.parameters.return_value = [Mock(numel=lambda: 1000, element_size=lambda: 4)]
        
        mock_pipeline_obj = Mock()
        mock_pipeline_obj.model = mock_model
        mock_pipeline_obj.return_value = [{"label": "POSITIVE", "score": 0.95}]
        mock_pipeline.return_value = mock_pipeline_obj
        
        # Create benchmark request
        request_data = {
            "text": "I love Red Hat products, they are amazing!",
            "model_type": "sentiment-analysis",
            "model_name": "distilbert-base-uncased-finetuned-sst-2-english",
            "test_name": "product_feedback_test",
            "iterations": 1,
            "include_quality_metrics": True
        }
        
        with patch('app.benchmark.ResourceMonitor') as mock_monitor_class:
            mock_monitor = Mock()
            mock_monitor.stop_monitoring.return_value = ResourceUtilization(
                cpu_usage=45.0, gpu_usage=None, disk_io=8.0,
                network_io=3.0, memory_peak=150.0, memory_average=130.0
            )
            mock_monitor_class.return_value = mock_monitor
            
            # Test API endpoint
            response = client.post("/benchmark", json=request_data)
            assert response.status_code == 200
            
            result = response.json()
            assert result["success"] is True
            assert result["model_name"] == request_data["model_name"]
            assert "performance_metrics" in result["results"]
            assert "resource_utilization" in result["results"]
            assert "quality_metrics" in result["results"]

# Integration test fixtures and utilities
@pytest.fixture
def sample_benchmark_request():
    """Fixture for sample benchmark request"""
    return AIBenchmarkRequest(
        text="This is a test message for benchmarking",
        model_type=ModelType.SENTIMENT_ANALYSIS,
        model_name="test-model",
        test_name="integration_test"
    )

@pytest.fixture
def mock_successful_result():
    """Fixture for successful benchmark result"""
    return Mock(
        benchmark_id=1,
        success=True,
        test_name="test",
        model_name="test-model",
        model_type=ModelType.SENTIMENT_ANALYSIS,
        error_message=None,
        performance_metrics=Mock(dict=Mock(return_value={"latency": 0.1})),
        resource_utilization=Mock(dict=Mock(return_value={"cpu_usage": 50})),
        quality_metrics=Mock(dict=Mock(return_value={"confidence_score": 0.9})),
        cost_estimate=0.001,
        timestamp=datetime.now()
    )