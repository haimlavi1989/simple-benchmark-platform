from pydantic import BaseModel
from typing import Dict, Any, Optional, List
from datetime import datetime
from enum import Enum

class ModelType(str, Enum):
    TEXT_GENERATION = "text-generation"
    SENTIMENT_ANALYSIS = "sentiment-analysis"
    QUESTION_ANSWERING = "question-answering"
    TEXT_CLASSIFICATION = "text-classification"
    TRANSLATION = "translation"
    SUMMARIZATION = "summarization"
    FEATURE_EXTRACTION = "feature-extraction"

class AIBenchmarkRequest(BaseModel):
    text: str
    model_type: ModelType
    model_name: str
    test_name: str = "default_test"
    iterations: int = 1
    include_quality_metrics: bool = True
    max_tokens: Optional[int] = None

class PerformanceMetrics(BaseModel):
    latency: float  # seconds
    throughput: float  # requests/tokens per second
    memory_usage: float  # MB
    model_size: float  # MB
    accuracy_score: Optional[float] = None
    load_time: float  # seconds
    inference_time: float  # seconds
    total_time: float  # seconds

class ResourceUtilization(BaseModel):
    cpu_usage: float  # percentage
    gpu_usage: Optional[float] = None  # percentage
    disk_io: float  # MB/s
    network_io: float  # MB/s
    memory_peak: float  # MB
    memory_average: float  # MB

class QualityMetrics(BaseModel):
    confidence_score: Optional[float] = None
    response_relevance: Optional[float] = None
    coherence: Optional[float] = None
    safety_score: Optional[float] = None
    output_length: int
    input_length: int

class AIBenchmarkResult(BaseModel):
    benchmark_id: int
    test_name: str
    model_name: str
    model_type: ModelType
    input_text: str
    output_text: str
    timestamp: datetime
    success: bool
    error_message: Optional[str] = None
    performance_metrics: PerformanceMetrics
    resource_utilization: ResourceUtilization
    quality_metrics: Optional[QualityMetrics] = None
    iterations: int
    cost_estimate: Optional[float] = None  # USD

class ModelComparison(BaseModel):
    model1: str
    model2: str
    task: str
    comparison_metrics: Dict[str, Dict[str, float]]
    winner: Optional[str] = None
    recommendation: Optional[str] = None

class BenchmarkStatus(BaseModel):
    benchmark_id: int
    status: str  # "queued", "running", "completed", "failed"
    progress: float  # 0-100
    estimated_time_remaining: Optional[int] = None  # seconds
    created_at: datetime
    updated_at: datetime