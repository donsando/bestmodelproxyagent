"""
Statistics tracking system using SQLite.
Logs every routing decision for analytics and debugging.
"""

import sqlite3
import logging
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List

logger = logging.getLogger(__name__)

DB_PATH = "data/router.db"


@dataclass
class RoutingRecord:
    """A single routing decision record."""
    timestamp: datetime
    category: str
    tier: int | str
    selected_model: str
    provider: str
    prompt_length: int
    confidence: float
    latency_ms: float
    estimated_cost: float
    success: bool
    error_message: Optional[str] = None


class StatsDB:
    """SQLite-based statistics database."""
    
    def __init__(self, db_path: str = DB_PATH):
        """
        Initialize statistics database.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        
        # Create data directory if needed
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self._init_db()
    
    def _init_db(self):
        """Create tables if they don't exist."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS routing_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        category TEXT NOT NULL,
                        tier TEXT NOT NULL,
                        selected_model TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        prompt_length INTEGER NOT NULL,
                        confidence REAL NOT NULL,
                        latency_ms REAL NOT NULL,
                        estimated_cost REAL NOT NULL,
                        success BOOLEAN NOT NULL,
                        error_message TEXT
                    )
                """)
                conn.commit()
                logger.info(f"Stats database initialized at {self.db_path}")
        except sqlite3.Error as e:
            logger.error(f"Failed to initialize stats database: {e}")
            raise
    
    def log_routing(self, record: RoutingRecord) -> bool:
        """
        Log a routing decision.
        
        Args:
            record: RoutingRecord with all details
        
        Returns:
            True if logged successfully, False otherwise
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO routing_events
                    (timestamp, category, tier, selected_model, provider, 
                     prompt_length, confidence, latency_ms, estimated_cost, 
                     success, error_message)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    record.timestamp.isoformat(),
                    record.category,
                    str(record.tier),
                    record.selected_model,
                    record.provider,
                    record.prompt_length,
                    record.confidence,
                    record.latency_ms,
                    record.estimated_cost,
                    record.success,
                    record.error_message,
                ))
                conn.commit()
                return True
        except sqlite3.Error as e:
            logger.error(f"Failed to log routing: {e}")
            return False
    
    def get_stats(self, limit: int = 1000) -> dict:
        """
        Get aggregated statistics.
        
        Args:
            limit: Maximum number of recent records to analyze
        
        Returns:
            Dict with statistics
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                
                # Total requests
                cursor = conn.execute("SELECT COUNT(*) as count FROM routing_events")
                total_requests = cursor.fetchone()["count"]
                
                # Category distribution
                cursor = conn.execute("""
                    SELECT category, COUNT(*) as count 
                    FROM routing_events 
                    GROUP BY category 
                    ORDER BY count DESC
                """)
                categories = {row["category"]: row["count"] for row in cursor.fetchall()}
                
                # Tier distribution
                cursor = conn.execute("""
                    SELECT tier, COUNT(*) as count 
                    FROM routing_events 
                    GROUP BY tier 
                    ORDER BY count DESC
                """)
                tiers = {row["tier"]: row["count"] for row in cursor.fetchall()}
                
                # Model usage
                cursor = conn.execute("""
                    SELECT selected_model, COUNT(*) as count 
                    FROM routing_events 
                    GROUP BY selected_model 
                    ORDER BY count DESC
                """)
                models = {row["selected_model"]: row["count"] for row in cursor.fetchall()}
                
                # Success rate
                cursor = conn.execute("""
                    SELECT 
                        SUM(CASE WHEN success=1 THEN 1 ELSE 0 END) as successful,
                        COUNT(*) as total
                    FROM routing_events
                """)
                row = cursor.fetchone()
                successful = row["successful"] or 0
                success_rate = (successful / row["total"] * 100) if row["total"] > 0 else 0
                
                # Average stats
                cursor = conn.execute("""
                    SELECT 
                        AVG(latency_ms) as avg_latency,
                        AVG(estimated_cost) as avg_cost,
                        AVG(confidence) as avg_confidence,
                        SUM(estimated_cost) as total_cost
                    FROM routing_events
                    WHERE success=1
                """)
                row = cursor.fetchone()
                
                return {
                    "total_requests": total_requests,
                    "success_rate": f"{success_rate:.1f}%",
                    "categories": categories,
                    "tiers": tiers,
                    "models": models,
                    "avg_latency_ms": round(row["avg_latency"] or 0, 2),
                    "avg_confidence": round(row["avg_confidence"] or 0, 2),
                    "estimated_total_cost": round(row["total_cost"] or 0, 4),
                }
        
        except sqlite3.Error as e:
            logger.error(f"Failed to get stats: {e}")
            return {"error": str(e)}
    
    def get_recent_requests(self, limit: int = 50) -> List[dict]:
        """
        Get recent routing requests.
        
        Args:
            limit: Number of recent requests to return
        
        Returns:
            List of recent routing records
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute("""
                    SELECT * FROM routing_events
                    ORDER BY timestamp DESC
                    LIMIT ?
                """, (limit,))
                
                return [dict(row) for row in cursor.fetchall()]
        
        except sqlite3.Error as e:
            logger.error(f"Failed to get recent requests: {e}")
            return []
    
    def clear_old_records(self, days: int = 30):
        """
        Delete records older than specified days.
        
        Args:
            days: Delete records older than this many days
        """
        try:
            from datetime import timedelta
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    "DELETE FROM routing_events WHERE timestamp < ?",
                    (cutoff,)
                )
                conn.commit()
                logger.info(f"Deleted {cursor.rowcount} records older than {days} days")
        
        except sqlite3.Error as e:
            logger.error(f"Failed to clear old records: {e}")


# Global stats instance
_global_stats: Optional[StatsDB] = None


def get_stats_db(db_path: str = DB_PATH) -> StatsDB:
    """Get or create the global stats database."""
    global _global_stats
    if _global_stats is None:
        _global_stats = StatsDB(db_path)
    return _global_stats


if __name__ == "__main__":
    # Test stats
    db = StatsDB()
    
    # Log a test record
    test_record = RoutingRecord(
        timestamp=datetime.now(),
        category="quick_code",
        tier=1,
        selected_model="deepseek-v4-pro",
        provider="deepseek",
        prompt_length=150,
        confidence=0.95,
        latency_ms=245.3,
        estimated_cost=0.0012,
        success=True
    )
    
    if db.log_routing(test_record):
        print("✅ Test record logged")
    
    stats = db.get_stats()
    print(f"\n✅ Statistics:")
    print(f"   Total requests: {stats['total_requests']}")
    print(f"   Success rate: {stats['success_rate']}")
    print(f"   Categories: {stats['categories']}")
    print(f"   Average latency: {stats['avg_latency_ms']}ms")
    print(f"   Estimated cost: ${stats['estimated_total_cost']}")
