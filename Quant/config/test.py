"""
Unit tests and runnable demonstration for the Config module.
"""
import unittest
import tempfile
import os
import yaml
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

from Quant.config.manager import ConfigManager

class ConfigTests(unittest.TestCase):
    """Test suite for the ConfigManager class."""

    # --- Dummy YAML Content for testing ---
    VALID_MODEL_YAML = """
    schema_type: model
    name: "macd_test_model"
    version: "1.0.0"
    description: "A simple trend-following model"
    type: "base"
    class_name: "MACDModel"
    module: "models.trend.macd"
    lookback_history: 50
    training_history: 252
    retrain_frequency: 21
    parameters:
      short_period: 12
      long_period: 26
    required_features:
      - "close"
    auxiliary_dependencies: []
    settings: {}
    """

    INVALID_MODEL_YAML = """
    schema_type: model
    version: "1.0.0"
    description: "Missing required fields: name, parameters"
    type: "base"
    class_name: "MACDModel"
    module: "models.trend.macd"
    required_features:
      - "close"
    """ # Missing 'name' and 'parameters' which are required by ConfigManager.validate_config

    VALID_BACKTEST_YAML = """
    schema_type: backtest
    name: "simple_backtest"
    description: "A basic backtest run"
    portfolio:
      initial_capital: 100000
    trading_costs:
      commission: 0.001
    metrics:
      - "sharpe_ratio"
    """ # Contains 'initial_capital' and 'trading_costs' which are required for 'backtest'


    def setUp(self):
        """Set up a temporary directory for config files."""
        # Create a temporary directory for unit tests
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_manager = ConfigManager(config_dir=str(self.temp_dir))
        
        (self.temp_dir / "models").mkdir(exist_ok=True)
        (self.temp_dir / "backtests").mkdir(exist_ok=True)

    def tearDown(self):
        """Clean up the temporary directory."""
        shutil.rmtree(self.temp_dir)

    # ========================================================================
    # Unit Test Cases
    # ========================================================================

    def _write_config_file(self, filename: str, content: str) -> Path:
        """Helper function to write content to a temporary config file."""
        file_path = self.temp_dir / filename
        with open(file_path, 'w') as f:
            f.write(content)
        return file_path

    def test_01_load_valid_model_config(self):
        """Test loading a valid model configuration."""
        self._write_config_file("models/valid_model.yaml", self.VALID_MODEL_YAML)
        config = self.config_manager.load_config("models/valid_model.yaml")
        self.assertIsInstance(config, dict)
        self.assertEqual(config.get('name'), 'macd_test_model')

    def test_02_load_valid_backtest_config(self):
        """Test loading a valid backtest configuration."""
        self._write_config_file("backtests/valid_backtest.yaml", self.VALID_BACKTEST_YAML)
        config = self.config_manager.load_config("backtests/valid_backtest.yaml")
        self.assertIsInstance(config, dict)
        self.assertEqual(config.get('name'), 'simple_backtest')
        
    def test_03_load_invalid_model_config_fails_validation(self):
        """Test that loading a config missing required fields fails validation."""
        self._write_config_file("models/invalid_model.yaml", self.INVALID_MODEL_YAML)
        with self.assertRaises(ValueError) as cm:
            self.config_manager.load_config("models/invalid_model.yaml")
        self.assertIn("Configuration validation failed", str(cm.exception))

    def test_04_save_config_creates_file(self):
        """Test saving a config to a YAML file."""
        config_data = yaml.safe_load(self.VALID_MODEL_YAML)
        output_path = "models/output_model.yaml"
        full_path = self.temp_dir / output_path
        self.config_manager.save_config(config_data, output_path)
        self.assertTrue(full_path.exists())

# ========================================================================
# Runnable File Operations Demonstration
# ========================================================================

def demonstrate_file_operations():
    """
    Demonstrates the creation, saving, and loading of configuration files,
    and prints the created files for inspection.
    """
    import shutil
    # Use a clear, non-temporary directory for the user to inspect
    DEMO_DIR = Path("quant_test_configs")
    
    print(f"\n{'='*70}")
    print(f"--- 🚀 Starting ConfigManager File Demonstration ---")
    print(f"Configuration files will be created in the folder: {DEMO_DIR.resolve()}")
    print(f"{'='*70}\n")
    
    # 1. Setup: Clean and Create Directory Structure
    if DEMO_DIR.exists():
        shutil.rmtree(DEMO_DIR)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    (DEMO_DIR / "models").mkdir(exist_ok=True)
    (DEMO_DIR / "backtests").mkdir(exist_ok=True)
    
    # Instantiate Manager
    manager = ConfigManager(config_dir=str(DEMO_DIR))
    
    # 2. Define Config Data
    model_data = yaml.safe_load(ConfigTests.VALID_MODEL_YAML)
    backtest_data = yaml.safe_load(ConfigTests.VALID_BACKTEST_YAML)
    
    model_path = "models/demo_model.yaml"
    backtest_path = "backtests/demo_backtest.yaml"
    
    # 3. Save Files
    print("--- 💾 Saving Configuration Files ---")
    try:
        manager.save_config(model_data, model_path)
        manager.save_config(backtest_data, backtest_path)
    except Exception as e:
        print(f"FATAL ERROR during save: {e}")
        return

    # 4. List and Print Created Files
    print("\n--- 📂 Contents of Created Files ---")
    print("-" * 35)
    for file_path in sorted(DEMO_DIR.rglob("*.yaml")):
        relative_path = file_path.relative_to(DEMO_DIR)
        print(f"File: {relative_path}")
        print("YAML Content:")
        try:
            with open(file_path, 'r') as f:
                # Print content indented
                content = f.read().strip()
                print("  " + content.replace('\n', '\n  '))
        except Exception as e:
            print(f"  [Error reading file: {e}]")
        print("-" * 35)
        
    # 5. Load and Verify Files
    print("\n--- 🔍 Loading and Verifying Files via ConfigManager ---")
    
    try:
        # Load Model Config
        loaded_model = manager.load_config(model_path)
        print(f"✅ Successfully loaded '{model_path}'.")
        print(f"   Model Name: {loaded_model['name']}")
        print(f"   Parameters: {loaded_model['parameters']}")
        
        # Load Backtest Config
        loaded_backtest = manager.load_config(backtest_path)
        print(f"✅ Successfully loaded '{backtest_path}'.")
        print(f"   Description: {loaded_backtest['description']}")
        print(f"   Initial Capital: {loaded_backtest['portfolio']['initial_capital']}")

        print("\nDemonstration complete! The ConfigManager correctly saved and loaded the files.")
        
    except Exception as e:
        print(f"FATAL ERROR during load: {e}")
    
    print(f"\n{'='*70}\n")
    print(f"NOTE: The folder '{DEMO_DIR}' was left for inspection.")
    print(f"Run standard unit tests with: python -m unittest {__name__}")
    print(f"\n{'='*70}")


if __name__ == '__main__':
    # Run the runnable demonstration requested by the user
    demonstrate_file_operations()

    # To run the formal unit tests:
    # unittest.main()
