import logging
import json
import uuid
import time
from contextvars import ContextVar

# Context variables for tracing
trace_id_var: ContextVar[str] = ContextVar("trace_id", default="")

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
            "trace_id": trace_id_var.get()
        }
        
        # Include extra kwargs if any
        if hasattr(record, "metrics"):
            log_record["metrics"] = record.metrics
            
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
            
        return json.dumps(log_record)

def setup_logging():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(JSONFormatter())
    logger.addHandler(console_handler)
    
    return logger

def get_logger(name):
    return logging.getLogger(name)

def log_event(logger, msg, level=logging.INFO, **metrics):
    extra = {"metrics": metrics} if metrics else {}
    logger.log(level, msg, extra=extra)
