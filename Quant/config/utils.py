"""
Config Module - Complete Implementation
========================================

Centralized configuration management with YAML loading, validation,
schema management, and environment variable support.
"""

import yaml
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime
import os
import re
from copy import deepcopy


from Quant.config.manager import ConfigManager

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def load_config(config_path: str, config_dir: str = "configs") -> Dict:
    """
    Convenience function to load a configuration.
    
    Args:
        config_path: Path to config file
        config_dir: Root config directory
        
    Returns:
        Configuration dictionary
    """
    manager = ConfigManager(config_dir)
    return manager.load_config(config_path)


def validate_config_file(config_path: str, config_dir: str = "configs") -> bool:
    """
    Validate a configuration file.
    
    Args:
        config_path: Path to config file
        config_dir: Root config directory
        
    Returns:
        True if valid, False otherwise
    """
    try:
        manager = ConfigManager(config_dir)
        manager.load_config(config_path, validate=True)
        return True
    except Exception as e:
        logging.error(f"Validation failed: {e}")
        return False


def create_config_template(schema_type: str, output_path: str,
                          config_dir: str = "configs") -> None:
    """
    Create a configuration template.
    
    Args:
        schema_type: Type of config
        output_path: Where to save
        config_dir: Root config directory
    """
    manager = ConfigManager(config_dir)
    manager.create_template(schema_type, output_path)
