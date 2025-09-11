"""
AI Model Benchmarking Platform - Main API
Red Hat Internal Tool for AI Model Evaluation and Comparison
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional, Dict, Any
import asyncio
from datetime import datetime

from .models import (
    AIBenchmarkRequest, AIBenchmarkResult, BenchmarkStatus, 
    ModelComparison, ModelType
)
from .benchmark import AIBenchmarkRunner
from .comparison import comparator
from .database import db

# Initialize FastAPI app
app = FastAPI(
    title="AI Model Benchmarking Platform",
    description="Red Hat Internal Tool for AI Model Performance Evaluation and Comparison",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware for internal Red Hat use
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8080"],  # Add Red Hat internal domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize benchmark runner
benchmark_runner = AIBenchmarkRunner()

# Background tasks storage
background_tasks = {}

@app.get("/", tags=["Health"])
async def root():
    """Root endpoint - API status"""
    return {
        "message": "AI Model Benchmarking Platform API",
        "version": "1.0.0",
        "description": "Red Hat Internal Tool for AI Model Evaluation",
        "docs": "/docs"
    }

@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint"""
    try:
        # Test database connection
        db.list_benchmarks(limit=1)
        return {
            "status": "healthy",
            "timestamp": datetime.now(),
            "database": "connected",
            "services": ["benchmarking", "comparison", "database"]
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "timestamp": datetime.now(),
            "error": str(e)
        }

@app.post("/benchmark", response_model=Dict[str, Any], tags=["Benchmarking"])
async def create_ai_benchmark(request: AIBenchmarkRequest, background_tasks: BackgroundTasks):
    """
    Create and run an AI model benchmark
    
    This endpoint runs comprehensive benchmarks measuring:
    - Performance metrics (latency, throughput, memory usage)
    - Resource utilization (CPU, GPU, disk, network)
    - Quality metrics (confidence, relevance, coherence)
    - Cost estimates
    """
    try:
        # Run benchmark
        result = await benchmark_runner.run_ai_benchmark(request)
        
        # Save to database in background
        if result.success:
            background_tasks.add_task(db.save_benchmark_result, result)
        
        return {
            "benchmark_id": result.benchmark_id,
            "status": "completed" if result.success else "failed",
            "test_name": result.test_name,
            "model_name": result.model_name,
            "model_type": result.model_type,
            "success": result.success,
            "error_message": result.error_message,
            "results": {
                "performance_metrics": result.performance_metrics.dict() if result.performance_metrics else None,
                "resource_utilization": result.resource_utilization.dict() if result.resource_utilization else None,
                "quality_metrics": result.quality_metrics.dict() if result.quality_metrics else None,
                "cost_estimate": result.cost_estimate,
                "timestamp": result.timestamp
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {str(e)}")

@app.get("/benchmark/{benchmark_id}", response_model=AIBenchmarkResult, tags=["Benchmarking"])
async def get_benchmark_result(benchmark_id: int):
    """
    Retrieve specific benchmark result by ID
    """
    # First check in-memory storage
    result = benchmark_runner.get_benchmark_result(benchmark_id)
    
    # If not found, check database
    if not result:
        result = db.get_benchmark_result(benchmark_id)
    
    if not result:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    
    return result

@app.get("/benchmarks", response_model=List[Dict[str, Any]], tags=["Benchmarking"])
async def list_benchmarks(
    test_name: Optional[str] = Query(None, description="Filter by test name"),
    model_name: Optional[str] = Query(None, description="Filter by model name"),
    model_type: Optional[str] = Query(None, description="Filter by model type"),
    limit: int = Query(100, description="Maximum number of results")
):
    """
    List benchmark results with optional filtering
    """
    try:
        results = db.list_benchmarks(
            test_name=test_name,
            model_name=model_name,
            model_type=model_type,
            limit=limit
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve benchmarks: {str(e)}")

@app.post("/compare", response_model=ModelComparison, tags=["Comparison"])
async def compare_ai_models(
    model1: str = Query(..., description="First model name to compare"),
    model2: str = Query(..., description="Second model name to compare"),
    task: str = Query(..., description="Task/model type for comparison"),
    weights: Optional[Dict[str, float]] = None
):
    """
    Compare two AI models based on benchmark results
    
    Provides comprehensive comparison including:
    - Performance metrics comparison
    - Resource utilization comparison
    - Cost analysis
    - Quality metrics comparison
    - Overall recommendation
    """
    try:
        comparison = comparator.compare_models(
            model1=model1,
            model2=model2,
            task=task,
            metric_weights=weights
        )
        return comparison
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison failed: {str(e)}")

@app.get("/leaderboard/{task}", response_model=List[Dict[str, Any]], tags=["Comparison"])
async def get_model_leaderboard(
    task: str,
    metric: str = Query("overall", description="Metric to sort by: overall, latency, throughput, memory, cost"),
    limit: int = Query(10, description="Number of models to return")
):
    """
    Get leaderboard of best performing models for a specific task
    """
    try:
        leaderboard = comparator.get_leaderboard(
            task=task,
            metric=metric,
            limit=limit
        )
        return leaderboard
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate leaderboard: {str(e)}")

@app.get("/models", response_model=List[str], tags=["Models"])
async def list_available_models():
    """
    List all models that have been benchmarked
    """
    try:
        results = db.list_benchmarks(limit=1000)
        models = list(set(result['model_name'] for result in results))
        return sorted(models)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve models: {str(e)}")

@app.get("/model-types", response_model=List[str], tags=["Models"])
async def list_model_types():
    """
    List all supported model types
    """
    return [model_type.value for model_type in ModelType]

@app.get("/stats", response_model=Dict[str, Any], tags=["Analytics"])
async def get_platform_statistics():
    """
    Get overall platform usage statistics
    """
    try:
        all_results = db.list_benchmarks(limit=10000)
        
        total_benchmarks = len(all_results)
        unique_models = len(set(result['model_name'] for result in all_results))
        successful_benchmarks = len([r for r in all_results if r['success']])
        
        model_type_counts = {}
        for result in all_results:
            model_type = result['model_type']
            model_type_counts[model_type] = model_type_counts.get(model_type, 0) + 1
        
        return {
            "total_benchmarks": total_benchmarks,
            "unique_models": unique_models,
            "successful_benchmarks": successful_benchmarks,
            "success_rate": (successful_benchmarks / total_benchmarks * 100) if total_benchmarks > 0 else 0,
            "model_type_distribution": model_type_counts,
            "platform_uptime": "operational"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve statistics: {str(e)}")

@app.post("/benchmark/batch", response_model=List[Dict[str, Any]], tags=["Benchmarking"])
async def run_batch_benchmarks(
    requests: List[AIBenchmarkRequest],
    background_tasks: BackgroundTasks
):
    """
    Run multiple benchmarks in batch
    Useful for comparing multiple models on the same task
    """
    try:
        results = []
        
        for request in requests:
            try:
                result = await benchmark_runner.run_ai_benchmark(request)
                
                # Save to database in background
                if result.success:
                    background_tasks.add_task(db.save_benchmark_result, result)
                
                results.append({
                    "benchmark_id": result.benchmark_id,
                    "status": "completed" if result.success else "failed",
                    "model_name": result.model_name,
                    "success": result.success,
                    "error_message": result.error_message,
                    "performance_summary": {
                        "latency": result.performance_metrics.latency if result.performance_metrics else None,
                        "throughput": result.performance_metrics.throughput if result.performance_metrics else None,
                        "memory_usage": result.performance_metrics.memory_usage if result.performance_metrics else None,
                        "cost_estimate": result.cost_estimate
                    }
                })
            except Exception as e:
                results.append({
                    "benchmark_id": None,
                    "status": "failed",
                    "model_name": request.model_name,
                    "success": False,
                    "error_message": str(e),
                    "performance_summary": None
                })
        
        return results
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch benchmark failed: {str(e)}")

# Example benchmark requests for Red Hat teams
@app.get("/examples", response_model=Dict[str, Any], tags=["Examples"])
async def get_benchmark_examples():
    """
    Get example benchmark requests for different use cases
    """
    return {
        "sentiment_analysis": {
            "text": "I love this new Red Hat product, it works great!",
            "model_type": "sentiment-analysis",
            "model_name": "distilbert-base-uncased-finetuned-sst-2-english",
            "test_name": "product_feedback_analysis"
        },
        "text_generation": {
            "text": "Red Hat OpenShift is",
            "model_type": "text-generation",
            "model_name": "gpt2",
            "test_name": "product_description_generation",
            "max_tokens": 50
        },
        "question_answering": {
            "text": "What is OpenShift? OpenShift is Red Hat's enterprise Kubernetes platform that provides developers and IT teams with a complete application platform for building, deploying, and managing applications.",
            "model_type": "question-answering",
            "model_name": "distilbert-base-cased-distilled-squad",
            "test_name": "documentation_qa"
        },
        "text_classification": {
            "text": "Critical security vulnerability found in authentication module",
            "model_type": "text-classification",
            "model_name": "distilbert-base-uncased",
            "test_name": "issue_classification"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)