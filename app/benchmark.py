import time
import psutil
import asyncio
import gc
import threading
from datetime import datetime
from typing import Dict, Any, Optional, List
import json
import os

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from transformers import pipeline, AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from .models import (
    AIBenchmarkRequest, AIBenchmarkResult, PerformanceMetrics,
    ResourceUtilization, QualityMetrics, ModelType
)

class ResourceMonitor:
    """Monitor system resources during benchmark execution"""
    
    def __init__(self):
        self.monitoring = False
        self.cpu_usage = []
        self.memory_usage = []
        self.disk_io = []
        self.network_io = []
        self.gpu_usage = []
        
    def start_monitoring(self):
        """Start resource monitoring in background thread"""
        self.monitoring = True
        self.cpu_usage = []
        self.memory_usage = []
        self.disk_io = []
        self.network_io = []
        self.gpu_usage = []
        
        def monitor():
            prev_disk = psutil.disk_io_counters()
            prev_net = psutil.net_io_counters()
            
            while self.monitoring:
                # CPU and Memory
                self.cpu_usage.append(psutil.cpu_percent(interval=0.1))
                self.memory_usage.append(psutil.virtual_memory().used / 1024 / 1024)  # MB
                
                # Disk I/O
                curr_disk = psutil.disk_io_counters()
                if prev_disk:
                    disk_read = (curr_disk.read_bytes - prev_disk.read_bytes) / 1024 / 1024  # MB/s
                    disk_write = (curr_disk.write_bytes - prev_disk.write_bytes) / 1024 / 1024
                    self.disk_io.append(disk_read + disk_write)
                prev_disk = curr_disk
                
                # Network I/O
                curr_net = psutil.net_io_counters()
                if prev_net:
                    net_sent = (curr_net.bytes_sent - prev_net.bytes_sent) / 1024 / 1024  # MB/s
                    net_recv = (curr_net.bytes_recv - prev_net.bytes_recv) / 1024 / 1024
                    self.network_io.append(net_sent + net_recv)
                prev_net = curr_net
                
                # GPU Usage (if available)
                if TORCH_AVAILABLE and torch.cuda.is_available():
                    try:
                        gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB
                        self.gpu_usage.append(gpu_memory)
                    except:
                        self.gpu_usage.append(0)
                else:
                    self.gpu_usage.append(0)
                
                time.sleep(0.1)
        
        self.monitor_thread = threading.Thread(target=monitor, daemon=True)
        self.monitor_thread.start()
    
    def stop_monitoring(self) -> ResourceUtilization:
        """Stop monitoring and return resource utilization summary"""
        self.monitoring = False
        if hasattr(self, 'monitor_thread'):
            self.monitor_thread.join(timeout=1.0)
        
        return ResourceUtilization(
            cpu_usage=sum(self.cpu_usage) / len(self.cpu_usage) if self.cpu_usage else 0,
            gpu_usage=sum(self.gpu_usage) / len(self.gpu_usage) if self.gpu_usage else None,
            disk_io=sum(self.disk_io) / len(self.disk_io) if self.disk_io else 0,
            network_io=sum(self.network_io) / len(self.network_io) if self.network_io else 0,
            memory_peak=max(self.memory_usage) if self.memory_usage else 0,
            memory_average=sum(self.memory_usage) / len(self.memory_usage) if self.memory_usage else 0
        )

class AIBenchmarkRunner:
    """Main AI benchmark runner for Red Hat AI Model evaluation"""
    
    def __init__(self):
        self.registered_benchmarks = {}
        self.benchmark_id_counter = 1
        self.results_storage = {}  # In-memory storage, replace with DB
        
    def register_benchmark(self, name: str, func):
        """Register a custom benchmark function"""
        self.registered_benchmarks[name] = func
    
    async def run_ai_benchmark(self, request: AIBenchmarkRequest) -> AIBenchmarkResult:
        """
        Run comprehensive AI model benchmark
        Measures: Performance, Resource Utilization, Quality
        """
        benchmark_id = self.benchmark_id_counter
        self.benchmark_id_counter += 1
        timestamp = datetime.now()
        
        # Initialize resource monitor
        resource_monitor = ResourceMonitor()
        
        try:
            # Start monitoring resources
            resource_monitor.start_monitoring()
            
            # Phase 1: Model Loading and Preparation
            start_load = time.perf_counter()
            model_pipeline, model_size = await self._load_model(request.model_name, request.model_type)
            load_time = time.perf_counter() - start_load
            
            # Phase 2: Run benchmark iterations
            inference_times = []
            outputs = []
            
            for iteration in range(request.iterations):
                # Phase 2a: Input preprocessing
                start_inference = time.perf_counter()
                
                # Run the actual inference
                if request.model_type == ModelType.TEXT_GENERATION:
                    result = await self._run_text_generation(model_pipeline, request.text, request.max_tokens)
                elif request.model_type == ModelType.SENTIMENT_ANALYSIS:
                    result = await self._run_sentiment_analysis(model_pipeline, request.text)
                elif request.model_type == ModelType.QUESTION_ANSWERING:
                    result = await self._run_question_answering(model_pipeline, request.text)
                elif request.model_type == ModelType.TEXT_CLASSIFICATION:
                    result = await self._run_text_classification(model_pipeline, request.text)
                elif request.model_type == ModelType.SUMMARIZATION:
                    result = await self._run_summarization(model_pipeline, request.text)
                else:
                    # Default fallback
                    result = await self._run_generic_pipeline(model_pipeline, request.text)
                
                inference_time = time.perf_counter() - start_inference
                inference_times.append(inference_time)
                outputs.append(result)
            
            # Stop resource monitoring
            resource_utilization = resource_monitor.stop_monitoring()
            
            # Calculate performance metrics
            avg_inference_time = sum(inference_times) / len(inference_times)
            total_time = load_time + sum(inference_times)
            
            # Calculate throughput (tokens/words per second)
            input_tokens = len(request.text.split())
            throughput = input_tokens * request.iterations / sum(inference_times) if sum(inference_times) > 0 else 0
            
            performance_metrics = PerformanceMetrics(
                latency=avg_inference_time,
                throughput=throughput,
                memory_usage=resource_utilization.memory_peak,
                model_size=model_size,
                load_time=load_time,
                inference_time=avg_inference_time,
                total_time=total_time
            )
            
            # Calculate quality metrics if requested
            quality_metrics = None
            if request.include_quality_metrics:
                quality_metrics = await self._calculate_quality_metrics(
                    request.text, outputs[0], request.model_type
                )
            
            # Estimate cost (simplified calculation)
            cost_estimate = self._estimate_cost(model_size, total_time, resource_utilization.gpu_usage or 0)
            
            # Create result object
            result = AIBenchmarkResult(
                benchmark_id=benchmark_id,
                test_name=request.test_name,
                model_name=request.model_name,
                model_type=request.model_type,
                input_text=request.text,
                output_text=str(outputs[0]) if outputs else "",
                timestamp=timestamp,
                success=True,
                performance_metrics=performance_metrics,
                resource_utilization=resource_utilization,
                quality_metrics=quality_metrics,
                iterations=request.iterations,
                cost_estimate=cost_estimate
            )
            
            # Store result (in-memory for now)
            self.results_storage[benchmark_id] = result
            
            # Cleanup
            del model_pipeline
            gc.collect()
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return result
            
        except Exception as e:
            # Stop monitoring in case of error
            resource_utilization = resource_monitor.stop_monitoring()
            
            return AIBenchmarkResult(
                benchmark_id=benchmark_id,
                test_name=request.test_name,
                model_name=request.model_name,
                model_type=request.model_type,
                input_text=request.text,
                output_text="",
                timestamp=timestamp,
                success=False,
                error_message=str(e),
                performance_metrics=PerformanceMetrics(
                    latency=0, throughput=0, memory_usage=0, model_size=0,
                    load_time=0, inference_time=0, total_time=0
                ),
                resource_utilization=resource_utilization,
                iterations=request.iterations
            )
    
    async def _load_model(self, model_name: str, model_type: ModelType) -> tuple:
        """Load model and return pipeline with model size"""
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("Transformers library not available")
        
        # Load model pipeline
        model_pipeline = pipeline(model_type.value, model=model_name)
        
        # Calculate model size
        model_size = self._calculate_model_size(model_pipeline.model)
        
        return model_pipeline, model_size
    
    def _calculate_model_size(self, model) -> float:
        """Calculate model size in MB"""
        if not TORCH_AVAILABLE:
            return 0.0
        
        total_params = 0
        try:
            for param in model.parameters():
                total_params += param.numel() * param.element_size()
            return total_params / 1024 / 1024  # Convert to MB
        except:
            return 0.0
    
    async def _run_text_generation(self, pipeline_obj, text: str, max_tokens: Optional[int] = None):
        """Run text generation benchmark"""
        max_length = max_tokens or 100
        return pipeline_obj(text, max_length=max_length, truncation=True)
    
    async def _run_sentiment_analysis(self, pipeline_obj, text: str):
        """Run sentiment analysis benchmark"""
        return pipeline_obj(text)
    
    async def _run_question_answering(self, pipeline_obj, text: str):
        """Run Q&A benchmark - expects context and question"""
        parts = text.split("?", 1)
        if len(parts) == 2:
            question = parts[0] + "?"
            context = parts[1].strip()
            return pipeline_obj(question=question, context=context)
        return pipeline_obj(question=text, context="No context provided")
    
    async def _run_text_classification(self, pipeline_obj, text: str):
        """Run text classification benchmark"""
        return pipeline_obj(text)
    
    async def _run_summarization(self, pipeline_obj, text: str):
        """Run summarization benchmark"""
        return pipeline_obj(text, max_length=100, min_length=10, truncation=True)
    
    async def _run_generic_pipeline(self, pipeline_obj, text: str):
        """Run generic pipeline benchmark"""
        return pipeline_obj(text)
    
    async def _calculate_quality_metrics(self, input_text: str, output: Any, model_type: ModelType) -> QualityMetrics:
        """Calculate quality metrics for the model output"""
        
        # Basic metrics
        input_length = len(input_text.split())
        output_length = len(str(output).split()) if output else 0
        
        # Extract confidence score if available
        confidence_score = None
        if isinstance(output, list) and len(output) > 0 and isinstance(output[0], dict):
            confidence_score = output[0].get('score')
        elif isinstance(output, dict):
            confidence_score = output.get('score')
        
        # Simple heuristics for other metrics
        response_relevance = min(1.0, len(str(output)) / max(1, len(input_text))) if output else 0
        coherence = confidence_score if confidence_score else 0.8  # Default heuristic
        safety_score = 0.95  # Default safe assumption
        
        return QualityMetrics(
            confidence_score=confidence_score,
            response_relevance=response_relevance,
            coherence=coherence,
            safety_score=safety_score,
            output_length=output_length,
            input_length=input_length
        )
    
    def _estimate_cost(self, model_size_mb: float, total_time_sec: float, gpu_usage: float) -> float:
        """Estimate cost in USD based on resource usage"""
        # Simplified cost calculation
        # Base cost per MB of model size per hour
        model_cost_per_hour = model_size_mb * 0.001  # $0.001 per MB per hour
        
        # Time-based cost
        time_cost = (total_time_sec / 3600) * model_cost_per_hour
        
        # GPU usage cost (if applicable)
        gpu_cost = 0
        if gpu_usage > 0:
            gpu_cost = (total_time_sec / 3600) * (gpu_usage / 100) * 0.50  # $0.50 per GPU hour
        
        return round(time_cost + gpu_cost, 6)
    
    def get_benchmark_result(self, benchmark_id: int) -> Optional[AIBenchmarkResult]:
        """Retrieve benchmark result by ID"""
        return self.results_storage.get(benchmark_id)
    
    def list_benchmarks(self, test_name: Optional[str] = None, model_name: Optional[str] = None) -> List[AIBenchmarkResult]:
        """List stored benchmark results with optional filtering"""
        results = list(self.results_storage.values())
        
        if test_name:
            results = [r for r in results if r.test_name == test_name]
        if model_name:
            results = [r for r in results if r.model_name == model_name]
        
        return results