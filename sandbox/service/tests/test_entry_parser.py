# Copyright (c) 2026 Harbin Institute of Technology.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Unit tests for entry_parser module - automatic class name extraction functionality.
"""

import os
from pathlib import Path
import site
abs_base = Path(__file__).parent.parent
site.addsitedir(str(abs_base))

import pytest
from layers.entry_parser import (
    extract_class_names, extract_class_names_regex, find_model_class,
    auto_extract_class_names, validate_class_names
)

# Sample code for testing
SIMPLE_TORCH_CODE = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, in_channels: int):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(in_channels, 64, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

def get_init_inputs():
    return [[16], {}]

def get_inputs():
    return [torch.randn(1, 16, 32, 32)]
"""

SIMPLE_TRITON_CODE = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def conv_kernel(x_ptr, w_ptr, y_ptr, BLOCK_SIZE: tl.constexpr):
    # Kernel implementation
    pass

class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super(ModelNew, self).__init__()
        # Triton implementation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use triton kernel
        pass
"""

MULTI_CLASS_CODE = """
import torch.nn as nn

class FirstClass(nn.Module):
    pass

class SecondClass(nn.Module):
    pass

class ThirdClass:
    pass
"""

NO_CLASS_CODE = """
import torch

def some_function():
    return torch.randn(10)

SOME_CONSTANT = 42
"""

SYNTAX_ERROR_CODE = "class InvalidSyntax("

def test_extract_class_names_simple():
    """Test extracting class names from simple code"""
    classes = extract_class_names(SIMPLE_TORCH_CODE)
    assert len(classes) == 1
    assert classes[0]['name'] == 'Model'
    assert 'Module' in classes[0]['bases'][0]  # nn.Module
    assert classes[0]['lineno'] == 5

def test_extract_class_names_multiple():
    """Test extracting multiple class names"""
    classes = extract_class_names(MULTI_CLASS_CODE)

    assert len(classes) == 3
    class_names = [cls['name'] for cls in classes]
    assert 'FirstClass' in class_names
    assert 'SecondClass' in class_names
    assert 'ThirdClass' in class_names

def test_extract_class_names_empty():
    """Test extracting from code with no classes"""
    classes = extract_class_names(NO_CLASS_CODE)
    assert len(classes) == 0

def test_extract_class_names_syntax_error():
    """Test fallback to regex when AST parsing fails"""
    # This should trigger fallback to regex parsing
    classes = extract_class_names(SYNTAX_ERROR_CODE)
    # Regex should also fail for this malformed code
    assert len(classes) == 0

def test_extract_class_names_regex_fallback():
    """Test regex-based extraction directly"""
    code = """
class TestClass(nn.Module):
    pass
"""
    classes = extract_class_names_regex(code)

    assert len(classes) == 1
    assert classes[0]['name'] == 'TestClass'
    assert classes[0]['bases'] == ['Module']  # Now can extract nn.Module bases

def test_find_model_class_single():
    """Test finding model class when only one exists"""
    classes = [{'name': 'Model', 'bases': ['nn.Module'], 'lineno': 1}]
    result = find_model_class(classes)
    assert result == 'Model'

def test_find_model_class_prefer_nn_module():
    """Test preferring nn.Module classes"""
    classes = [
        {'name': 'RegularClass', 'bases': [], 'lineno': 1},
        {'name': 'ModelClass', 'bases': ['nn.Module'], 'lineno': 2}
    ]
    result = find_model_class(classes)
    assert result == 'ModelClass'

def test_find_model_class_multiple_nn_modules():
    """Test handling multiple nn.Module classes"""
    classes = [
        {'name': 'FirstModel', 'bases': ['nn.Module'], 'lineno': 1},
        {'name': 'SecondModel', 'bases': ['nn.Module'], 'lineno': 2}
    ]
    result = find_model_class(classes)
    assert result == 'FirstModel'  # Should return first one

def test_find_model_class_empty():
    """Test finding model class with empty list"""
    result = find_model_class([])
    assert result is None

def test_auto_extract_class_names_success():
    """Test successful auto-extraction"""
    torch_class, triton_class = auto_extract_class_names(
        SIMPLE_TORCH_CODE, SIMPLE_TRITON_CODE
    )

    assert torch_class == 'Model'
    assert triton_class == 'ModelNew'

def test_auto_extract_class_names_failure():
    """Test auto-extraction when no classes found"""
    torch_class, triton_class = auto_extract_class_names(
        NO_CLASS_CODE, NO_CLASS_CODE
    )

    assert torch_class is None
    assert triton_class is None

def test_validate_class_names_success():
    """Test successful class name validation"""
    is_valid, error_msg = validate_class_names(
        SIMPLE_TORCH_CODE, SIMPLE_TRITON_CODE,
        'Model', 'ModelNew'
    )

    assert is_valid is True
    assert error_msg == ""

def test_validate_class_names_torch_not_found():
    """Test validation failure for torch class"""
    is_valid, error_msg = validate_class_names(
        SIMPLE_TORCH_CODE, SIMPLE_TRITON_CODE,
        'NonExistentClass', 'ModelNew'
    )

    assert is_valid is False
    assert 'NonExistentClass' in error_msg
    assert 'not found in code' in error_msg

def test_validate_class_names_triton_not_found():
    """Test validation failure for triton class"""
    is_valid, error_msg = validate_class_names(
        SIMPLE_TORCH_CODE, SIMPLE_TRITON_CODE,
        'Model', 'NonExistentClass'
    )

    assert is_valid is False
    assert 'NonExistentClass' in error_msg
    assert 'not found in code' in error_msg

def test_real_world_example():
    """Test with real-world example code (from sample data)"""
    torch_code = """import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple):
        super(Model, self).__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_transpose3d(x)

def get_init_inputs():
    return [16, 32, (2, 3, 4)]

def get_inputs():
    return [torch.randn(16, 16, 8, 16, 16)]
"""

    triton_code = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def conv_transpose3d_kernel(*args):
    pass

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass
"""

    # Test auto-extraction
    torch_class, triton_class = auto_extract_class_names(torch_code, triton_code)
    assert torch_class == 'Model'
    assert triton_class == 'ModelNew'

    # Test validation
    is_valid, error_msg = validate_class_names(
        torch_code, triton_code, torch_class, triton_class
    )
    assert is_valid is True
    assert error_msg == ""

def test_edge_case_class_with_inheritance():
    """Test class with complex inheritance"""
    code = """
import torch.nn as nn
from some.module import BaseClass

class ComplexModel(BaseClass, nn.Module):
    pass
"""
    classes = extract_class_names(code)
    assert len(classes) == 1
    assert classes[0]['name'] == 'ComplexModel'
    # Should capture both base classes
    assert len(classes[0]['bases']) == 2

def test_edge_case_nested_classes():
    """Test handling of nested classes"""
    code = """
class OuterClass:
    class InnerClass:
        pass
"""
    classes = extract_class_names(code)
    # Should find both classes
    assert len(classes) == 2
    class_names = [cls['name'] for cls in classes]
    assert 'OuterClass' in class_names
    assert 'InnerClass' in class_names


class TestEntryParserIntegration:
    """Integration tests for code parser with eval module"""

    def test_integration_with_eval_config(self):
        """Test integration pattern that would be used in eval.py"""
        torch_code = SIMPLE_TORCH_CODE
        triton_code = SIMPLE_TRITON_CODE

        # Simulate the logic in eval.py
        torch_class = None  # User didn't provide
        triton_class = None  # User didn't provide

        # Auto-extract
        if not torch_class or not triton_class:
            auto_torch_class, auto_triton_class = auto_extract_class_names(
                torch_code, triton_code
            )

            torch_class = torch_class or auto_torch_class
            triton_class = triton_class or auto_triton_class

        # Validate
        assert torch_class is not None
        assert triton_class is not None

        is_valid, error_msg = validate_class_names(
            torch_code, triton_code, torch_class, triton_class
        )

        assert is_valid is True
        assert torch_class == 'Model'
        assert triton_class == 'ModelNew'

    def test_integration_partial_user_input(self):
        """Test when user provides one class name but not the other"""
        torch_code = SIMPLE_TORCH_CODE
        triton_code = SIMPLE_TRITON_CODE

        # User provides only torch_class
        torch_class = "Model"  # User provided
        triton_class = None    # User didn't provide

        # Auto-extract what's missing
        if not torch_class or not triton_class:
            auto_torch_class, auto_triton_class = auto_extract_class_names(
                torch_code, triton_code
            )

            torch_class = torch_class or auto_torch_class
            triton_class = triton_class or auto_triton_class

        # Validate final result
        assert torch_class is not None
        assert triton_class is not None

        is_valid, error_msg = validate_class_names(
            torch_code, triton_code, torch_class, triton_class
        )

        assert is_valid is True
        assert torch_class == 'Model'
        assert triton_class == 'ModelNew'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
