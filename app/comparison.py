"""
Model comparison utilities for AI Benchmark Platform
Provides comprehensive comparison between different AI models
"""

from typing import Dict, Any, List, Optional, Tuple
import statistics
from .models import AIBenchmarkResult, ModelComparison
from .database import db

class ModelComparator:
    """Handles comparison between different AI models"""
    
    def __init__(self):
        pass
    
    def compare_models(
        self,
        model1: str,
        model2: str,
        task: str,
        metric_weights: Optional[Dict[str, float]] = None
    ) -> ModelComparison:
        """
        Compare two models based on benchmark results
        
        Args:
            model1: Name of first model
            model2: Name of second model
            task: Task/model type to compare
            metric_weights: Optional weights for different metrics
        
        Returns:
            ModelComparison object with detailed comparison
        """
        # Default metric weights (can be customized by Red Hat teams)
        if metric_weights is None:
            metric_weights = {
                "latency": 0.25,      # Lower is better
                "throughput": 0.20,   # Higher is better
                "memory_usage": 0.15, # Lower is better
                "model_size": 0.10,   # Lower is better (for deployment)
                "cpu_usage": 0.10,    # Lower is better
                "cost": 0.10,         # Lower is better
                "quality": 0.10       # Higher is better
            }
        
        # Get benchmark results for both models
        model1_results = self._get_model_results(model1, task)
        model2_results = self._get_model_results(model2, task)
        
        if not model1_results or not model2_results:
            return ModelComparison(
                model1=model1,
                model2=model2,
                task=task,
                comparison_metrics={},
                winner=None,
                recommendation="Insufficient data for comparison"
            )
        
        # Calculate average metrics for each model
        model1_avg = self._calculate_average_metrics(model1_results)
        model2_avg = self._calculate_average_metrics(model2_results)
        
        # Perform detailed comparison
        comparison_metrics = self._detailed_comparison(model1_avg, model2_avg)
        
        # Calculate overall winner
        winner, recommendation = self._determine_winner(
            model1, model2, comparison_metrics, metric_weights
        )
        
        comparison = ModelComparison(
            model1=model1,
            model2=model2,
            task=task,
            comparison_metrics=comparison_metrics,
            winner=winner,
            recommendation=recommendation
        )
        
        # Save comparison to database
        db.save_model_comparison(comparison)
        
        return comparison
    
    def _get_model_results(self, model_name: str, task: str) -> List[AIBenchmarkResult]:
        """Get all benchmark results for a specific model and task"""
        # This would query the database for results
        # For now, return empty list as placeholder
        results = db.list_benchmarks(model_name=model_name, model_type=task)
        
        # Convert database results to AIBenchmarkResult objects
        benchmark_results = []
        for result_dict in results:
            try:
                result = db.get_benchmark_result(result_dict['id'])
                if result:
                    benchmark_results.append(result)
            except Exception as e:
                continue
        
        return benchmark_results
    
    def _calculate_average_metrics(self, results: List[AIBenchmarkResult]) -> Dict[str, float]:
        """Calculate average metrics across multiple benchmark runs"""
        if not results:
            return {}
        
        # Collect all metrics
        latencies = []
        throughputs = []
        memory_usages = []
        model_sizes = []
        cpu_usages = []
        gpu_usages = []
        costs = []
        confidence_scores = []
        
        for result in results:
            if result.success and result.performance_metrics:
                latencies.append(result.performance_metrics.latency)
                throughputs.append(result.performance_metrics.throughput)
                memory_usages.append(result.performance_metrics.memory_usage)
                model_sizes.append(result.performance_metrics.model_size)
                
                if result.resource_utilization:
                    cpu_usages.append(result.resource_utilization.cpu_usage)
                    if result.resource_utilization.gpu_usage:
                        gpu_usages.append(result.resource_utilization.gpu_usage)
                
                if result.cost_estimate:
                    costs.append(result.cost_estimate)
                
                if result.quality_metrics and result.quality_metrics.confidence_score:
                    confidence_scores.append(result.quality_metrics.confidence_score)
        
        # Calculate averages
        avg_metrics = {
            "latency": statistics.mean(latencies) if latencies else 0,
            "throughput": statistics.mean(throughputs) if throughputs else 0,
            "memory_usage": statistics.mean(memory_usages) if memory_usages else 0,
            "model_size": statistics.mean(model_sizes) if model_sizes else 0,
            "cpu_usage": statistics.mean(cpu_usages) if cpu_usages else 0,
            "gpu_usage": statistics.mean(gpu_usages) if gpu_usages else 0,
            "cost": statistics.mean(costs) if costs else 0,
            "confidence_score": statistics.mean(confidence_scores) if confidence_scores else 0,
            "sample_size": len(results)
        }
        
        return avg_metrics
    
    def _detailed_comparison(
        self,
        model1_metrics: Dict[str, float],
        model2_metrics: Dict[str, float]
    ) -> Dict[str, Dict[str, float]]:
        """Perform detailed metric-by-metric comparison"""
        
        comparison = {
            "performance": {},
            "resource_usage": {},
            "cost": {},
            "quality": {},
            "summary": {}
        }
        
        # Performance comparison (lower latency is better, higher throughput is better)
        comparison["performance"] = {
            "latency": {
                "model1": model1_metrics.get("latency", 0),
                "model2": model2_metrics.get("latency", 0),
                "improvement": self._calculate_improvement(
                    model2_metrics.get("latency", 0),
                    model1_metrics.get("latency", 0),
                    lower_is_better=True
                )
            },
            "throughput": {
                "model1": model1_metrics.get("throughput", 0),
                "model2": model2_metrics.get("throughput", 0),
                "improvement": self._calculate_improvement(
                    model1_metrics.get("throughput", 0),
                    model2_metrics.get("throughput", 0),
                    lower_is_better=False
                )
            }
        }
        
        # Resource usage comparison (lower is better)
        comparison["resource_usage"] = {
            "memory_usage": {
                "model1": model1_metrics.get("memory_usage", 0),
                "model2": model2_metrics.get("memory_usage", 0),
                "improvement": self._calculate_improvement(
                    model2_metrics.get("memory_usage", 0),
                    model1_metrics.get("memory_usage", 0),
                    lower_is_better=True
                )
            },
            "cpu_usage": {
                "model1": model1_metrics.get("cpu_usage", 0),
                "model2": model2_metrics.get("cpu_usage", 0),
                "improvement": self._calculate_improvement(
                    model2_metrics.get("cpu_usage", 0),
                    model1_metrics.get("cpu_usage", 0),
                    lower_is_better=True
                )
            },
            "model_size": {
                "model1": model1_metrics.get("model_size", 0),
                "model2": model2_metrics.get("model_size", 0),
                "improvement": self._calculate_improvement(
                    model2_metrics.get("model_size", 0),
                    model1_metrics.get("model_size", 0),
                    lower_is_better=True
                )
            }
        }
        
        # Cost comparison (lower is better)
        comparison["cost"] = {
            "estimated_cost": {
                "model1": model1_metrics.get("cost", 0),
                "model2": model2_metrics.get("cost", 0),
                "improvement": self._calculate_improvement(
                    model2_metrics.get("cost", 0),
                    model1_metrics.get("cost", 0),
                    lower_is_better=True
                )
            }
        }
        
        # Quality comparison (higher is better)
        comparison["quality"] = {
            "confidence_score": {
                "model1": model1_metrics.get("confidence_score", 0),
                "model2": model2_metrics.get("confidence_score", 0),
                "improvement": self._calculate_improvement(
                    model1_metrics.get("confidence_score", 0),
                    model2_metrics.get("confidence_score", 0),
                    lower_is_better=False
                )
            }
        }
        
        # Summary statistics
        comparison["summary"] = {
            "model1_sample_size": model1_metrics.get("sample_size", 0),
            "model2_sample_size": model2_metrics.get("sample_size", 0),
            "total_metrics_compared": 7
        }
        
        return comparison
    
    def _calculate_improvement(
        self,
        baseline: float,
        comparison: float,
        lower_is_better: bool = True
    ) -> float:
        """Calculate percentage improvement between two values"""
        if baseline == 0:
            return 0.0
        
        if lower_is_better:
            # For metrics where lower is better (latency, memory, cost)
            improvement = ((baseline - comparison) / baseline) * 100
        else:
            # For metrics where higher is better (throughput, accuracy)
            improvement = ((comparison - baseline) / baseline) * 100
        
        return round(improvement, 2)
    
    def _determine_winner(
        self,
        model1: str,
        model2: str,
        comparison_metrics: Dict[str, Dict[str, Any]],
        weights: Dict[str, float]
    ) -> Tuple[Optional[str], str]:
        """Determine overall winner based on weighted metrics"""
        
        model1_score = 0
        model2_score = 0
        
        # Score based on improvements in each category
        categories = {
            "latency": ("performance", "latency"),
            "throughput": ("performance", "throughput"),
            "memory_usage": ("resource_usage", "memory_usage"),
            "model_size": ("resource_usage", "model_size"),
            "cpu_usage": ("resource_usage", "cpu_usage"),
            "cost": ("cost", "estimated_cost"),
            "quality": ("quality", "confidence_score")
        }
        
        for weight_key, (category, metric) in categories.items():
            if category in comparison_metrics and metric in comparison_metrics[category]:
                improvement = comparison_metrics[category][metric].get("improvement", 0)
                weight = weights.get(weight_key, 0)
                
                if improvement > 0:
                    # Model2 is better
                    model2_score += improvement * weight
                else:
                    # Model1 is better
                    model1_score += abs(improvement) * weight
        
        # Determine winner
        if abs(model1_score - model2_score) < 5:  # Less than 5% difference
            winner = None
            recommendation = f"Models are very close in performance. Choose based on specific requirements:\n"
            recommendation += f"- {model1}: {model1_score:.1f} points\n"
            recommendation += f"- {model2}: {model2_score:.1f} points"
        elif model1_score > model2_score:
            winner = model1
            recommendation = f"{model1} is recommended with {model1_score:.1f} vs {model2_score:.1f} points."
        else:
            winner = model2
            recommendation = f"{model2} is recommended with {model2_score:.1f} vs {model1_score:.1f} points."
        
        return winner, recommendation
    
    def get_leaderboard(self, task: str, metric: str = "overall", limit: int = 10) -> List[Dict[str, Any]]:
        """Get leaderboard of models for a specific task"""
        # Get all models for the task
        all_results = db.list_benchmarks(model_type=task, limit=1000)
        
        # Group by model name
        model_groups = {}
        for result_dict in all_results:
            model_name = result_dict['model_name']
            if model_name not in model_groups:
                model_groups[model_name] = []
            
            # Get full result
            full_result = db.get_benchmark_result(result_dict['id'])
            if full_result and full_result.success:
                model_groups[model_name].append(full_result)
        
        # Calculate average metrics for each model
        leaderboard = []
        for model_name, results in model_groups.items():
            avg_metrics = self._calculate_average_metrics(results)
            if avg_metrics:
                leaderboard.append({
                    "model_name": model_name,
                    "avg_latency": avg_metrics.get("latency", 0),
                    "avg_throughput": avg_metrics.get("throughput", 0),
                    "avg_memory_usage": avg_metrics.get("memory_usage", 0),
                    "avg_cost": avg_metrics.get("cost", 0),
                    "sample_size": avg_metrics.get("sample_size", 0),
                    "confidence_score": avg_metrics.get("confidence_score", 0)
                })
        
        # Sort by requested metric
        if metric == "latency":
            leaderboard.sort(key=lambda x: x["avg_latency"])
        elif metric == "throughput":
            leaderboard.sort(key=lambda x: x["avg_throughput"], reverse=True)
        elif metric == "memory":
            leaderboard.sort(key=lambda x: x["avg_memory_usage"])
        elif metric == "cost":
            leaderboard.sort(key=lambda x: x["avg_cost"])
        else:  # overall - simple scoring
            for item in leaderboard:
                # Simple overall score (lower is better, normalized)
                score = (
                    item["avg_latency"] * 0.3 +
                    (1/max(item["avg_throughput"], 0.1)) * 0.3 +
                    item["avg_memory_usage"] * 0.2 +
                    item["avg_cost"] * 0.2
                )
                item["overall_score"] = score
            leaderboard.sort(key=lambda x: x.get("overall_score", float('inf')))
        
        return leaderboard[:limit]

# Global comparator instance
comparator = ModelComparator()