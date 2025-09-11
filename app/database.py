"""
Database operations for AI Benchmark Platform
Supports both SQLite (for development) and PostgreSQL (for production)
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Dict, Any, Optional, List
from .models import AIBenchmarkResult, ModelComparison, PerformanceMetrics, ResourceUtilization, QualityMetrics, ModelType

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///benchmarks.db")

class DatabaseManager:
    """Handles all database operations for the AI Benchmark Platform"""
    
    def __init__(self, database_url: str = DATABASE_URL):
        self.database_url = database_url
        self.init_database()
    
    def init_database(self):
        """Initialize database with required tables"""
        if self.database_url.startswith("sqlite"):
            self.init_sqlite()
        else:
            # PostgreSQL initialization would go here
            pass
    
    def init_sqlite(self):
        """Initialize SQLite database"""
        db_file = self.database_url.replace("sqlite:///", "")
        
        with sqlite3.connect(db_file) as conn:
            cursor = conn.cursor()
            
            # Create benchmarks table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS benchmarks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    test_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_type TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    output_text TEXT,
                    success BOOLEAN NOT NULL,
                    error_message TEXT,
                    iterations INTEGER DEFAULT 1,
                    cost_estimate REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create performance_metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS performance_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    benchmark_id INTEGER REFERENCES benchmarks(id),
                    latency REAL NOT NULL,
                    throughput REAL NOT NULL,
                    memory_usage REAL NOT NULL,
                    model_size REAL NOT NULL,
                    accuracy_score REAL,
                    load_time REAL NOT NULL,
                    inference_time REAL NOT NULL,
                    total_time REAL NOT NULL
                )
            """)
            
            # Create resource_utilization table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS resource_utilization (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    benchmark_id INTEGER REFERENCES benchmarks(id),
                    cpu_usage REAL NOT NULL,
                    gpu_usage REAL,
                    disk_io REAL NOT NULL,
                    network_io REAL NOT NULL,
                    memory_peak REAL NOT NULL,
                    memory_average REAL NOT NULL
                )
            """)
            
            # Create quality_metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS quality_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    benchmark_id INTEGER REFERENCES benchmarks(id),
                    confidence_score REAL,
                    response_relevance REAL,
                    coherence REAL,
                    safety_score REAL,
                    output_length INTEGER NOT NULL,
                    input_length INTEGER NOT NULL
                )
            """)
            
            # Create model_comparisons table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model1 TEXT NOT NULL,
                    model2 TEXT NOT NULL,
                    task TEXT NOT NULL,
                    comparison_data TEXT NOT NULL,  -- JSON string
                    winner TEXT,
                    recommendation TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.commit()
    
    def save_benchmark_result(self, result: AIBenchmarkResult) -> int:
        """Save complete benchmark result to database"""
        if self.database_url.startswith("sqlite"):
            return self._save_benchmark_sqlite(result)
        else:
            # PostgreSQL save would go here
            pass
    
    def _save_benchmark_sqlite(self, result: AIBenchmarkResult) -> int:
        """Save benchmark result to SQLite database"""
        db_file = self.database_url.replace("sqlite:///", "")
        
        with sqlite3.connect(db_file) as conn:
            cursor = conn.cursor()
            
            # Insert main benchmark record
            cursor.execute("""
                INSERT INTO benchmarks 
                (test_name, model_name, model_type, input_text, output_text, 
                 success, error_message, iterations, cost_estimate, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                result.test_name,
                result.model_name,
                result.model_type.value,
                result.input_text,
                result.output_text,
                result.success,
                result.error_message,
                result.iterations,
                result.cost_estimate,
                result.timestamp.isoformat()
            ))
            
            benchmark_id = cursor.lastrowid
            
            # Insert performance metrics
            perf = result.performance_metrics
            cursor.execute("""
                INSERT INTO performance_metrics 
                (benchmark_id, latency, throughput, memory_usage, model_size,
                 accuracy_score, load_time, inference_time, total_time)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                benchmark_id,
                perf.latency,
                perf.throughput,
                perf.memory_usage,
                perf.model_size,
                perf.accuracy_score,
                perf.load_time,
                perf.inference_time,
                perf.total_time
            ))
            
            # Insert resource utilization
            res = result.resource_utilization
            cursor.execute("""
                INSERT INTO resource_utilization 
                (benchmark_id, cpu_usage, gpu_usage, disk_io, network_io,
                 memory_peak, memory_average)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                benchmark_id,
                res.cpu_usage,
                res.gpu_usage,
                res.disk_io,
                res.network_io,
                res.memory_peak,
                res.memory_average
            ))
            
            # Insert quality metrics if available
            if result.quality_metrics:
                qual = result.quality_metrics
                cursor.execute("""
                    INSERT INTO quality_metrics 
                    (benchmark_id, confidence_score, response_relevance, coherence,
                     safety_score, output_length, input_length)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    benchmark_id,
                    qual.confidence_score,
                    qual.response_relevance,
                    qual.coherence,
                    qual.safety_score,
                    qual.output_length,
                    qual.input_length
                ))
            
            conn.commit()
            return benchmark_id
    
    def get_benchmark_result(self, benchmark_id: int) -> Optional[AIBenchmarkResult]:
        """Retrieve complete benchmark result by ID"""
        if self.database_url.startswith("sqlite"):
            return self._get_benchmark_sqlite(benchmark_id)
        else:
            # PostgreSQL retrieval would go here
            pass
    
    def _get_benchmark_sqlite(self, benchmark_id: int) -> Optional[AIBenchmarkResult]:
        """Retrieve benchmark result from SQLite database"""
        db_file = self.database_url.replace("sqlite:///", "")
        
        with sqlite3.connect(db_file) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Get main benchmark record
            cursor.execute("""
                SELECT * FROM benchmarks WHERE id = ?
            """, (benchmark_id,))
            
            bench_row = cursor.fetchone()
            if not bench_row:
                return None
            
            # Get performance metrics
            cursor.execute("""
                SELECT * FROM performance_metrics WHERE benchmark_id = ?
            """, (benchmark_id,))
            perf_row = cursor.fetchone()
            
            # Get resource utilization
            cursor.execute("""
                SELECT * FROM resource_utilization WHERE benchmark_id = ?
            """, (benchmark_id,))
            res_row = cursor.fetchone()
            
            # Get quality metrics
            cursor.execute("""
                SELECT * FROM quality_metrics WHERE benchmark_id = ?
            """, (benchmark_id,))
            qual_row = cursor.fetchone()
            
            # Construct result object
            performance_metrics = PerformanceMetrics(
                latency=perf_row['latency'],
                throughput=perf_row['throughput'],
                memory_usage=perf_row['memory_usage'],
                model_size=perf_row['model_size'],
                accuracy_score=perf_row['accuracy_score'],
                load_time=perf_row['load_time'],
                inference_time=perf_row['inference_time'],
                total_time=perf_row['total_time']
            ) if perf_row else None
            
            resource_utilization = ResourceUtilization(
                cpu_usage=res_row['cpu_usage'],
                gpu_usage=res_row['gpu_usage'],
                disk_io=res_row['disk_io'],
                network_io=res_row['network_io'],
                memory_peak=res_row['memory_peak'],
                memory_average=res_row['memory_average']
            ) if res_row else None
            
            quality_metrics = QualityMetrics(
                confidence_score=qual_row['confidence_score'],
                response_relevance=qual_row['response_relevance'],
                coherence=qual_row['coherence'],
                safety_score=qual_row['safety_score'],
                output_length=qual_row['output_length'],
                input_length=qual_row['input_length']
            ) if qual_row else None
            
            return AIBenchmarkResult(
                benchmark_id=bench_row['id'],
                test_name=bench_row['test_name'],
                model_name=bench_row['model_name'],
                model_type=ModelType(bench_row['model_type']),
                input_text=bench_row['input_text'],
                output_text=bench_row['output_text'],
                timestamp=datetime.fromisoformat(bench_row['created_at']),
                success=bool(bench_row['success']),
                error_message=bench_row['error_message'],
                performance_metrics=performance_metrics,
                resource_utilization=resource_utilization,
                quality_metrics=quality_metrics,
                iterations=bench_row['iterations'],
                cost_estimate=bench_row['cost_estimate']
            )
    
    def list_benchmarks(
        self,
        test_name: Optional[str] = None,
        model_name: Optional[str] = None,
        model_type: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """List benchmark results with optional filtering"""
        if self.database_url.startswith("sqlite"):
            return self._list_benchmarks_sqlite(test_name, model_name, model_type, limit)
        else:
            # PostgreSQL listing would go here
            pass
    
    def _list_benchmarks_sqlite(
        self,
        test_name: Optional[str] = None,
        model_name: Optional[str] = None,
        model_type: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """List benchmarks from SQLite database"""
        db_file = self.database_url.replace("sqlite:///", "")
        
        with sqlite3.connect(db_file) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            query = "SELECT * FROM benchmarks WHERE 1=1"
            params = []
            
            if test_name:
                query += " AND test_name = ?"
                params.append(test_name)
            if model_name:
                query += " AND model_name = ?"
                params.append(model_name)
            if model_type:
                query += " AND model_type = ?"
                params.append(model_type)
            
            query += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            return [dict(row) for row in rows]
    
    def save_model_comparison(self, comparison: ModelComparison) -> int:
        """Save model comparison result"""
        if self.database_url.startswith("sqlite"):
            return self._save_comparison_sqlite(comparison)
        else:
            # PostgreSQL save would go here
            pass
    
    def _save_comparison_sqlite(self, comparison: ModelComparison) -> int:
        """Save model comparison to SQLite database"""
        db_file = self.database_url.replace("sqlite:///", "")
        
        with sqlite3.connect(db_file) as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO model_comparisons 
                (model1, model2, task, comparison_data, winner, recommendation)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                comparison.model1,
                comparison.model2,
                comparison.task,
                json.dumps(comparison.comparison_metrics),
                comparison.winner,
                comparison.recommendation
            ))
            
            conn.commit()
            return cursor.lastrowid

# Global database instance
db = DatabaseManager()