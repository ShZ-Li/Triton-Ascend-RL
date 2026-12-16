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
Code parsing utilities for automatic class name extraction.
"""

import ast
import re
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ClassExtractor(ast.NodeVisitor):
    """AST visitor to extract class definitions"""

    def __init__(self):
        self.classes = []

    def visit_ClassDef(self, node):
        """Visit class definition nodes"""
        # Extract class name and base classes
        base_names = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                base_names.append(base.id)
            elif isinstance(base, ast.Attribute):
                # Handle cases like torch.nn.Module
                base_names.append(ast.unparse(base))

        self.classes.append({
            'name': node.name,
            'bases': base_names,
            'lineno': node.lineno
        })
        self.generic_visit(node)


def extract_class_names(code: str) -> List[dict]:
    """
    Extract all class names from Python code using AST parsing.

    Args:
        code: Python source code string

    Returns:
        List of dictionaries with class info: [{'name': str, 'bases': List[str], 'lineno': int}]
    """
    try:
        tree = ast.parse(code)
        extractor = ClassExtractor()
        extractor.visit(tree)
        return extractor.classes
    except SyntaxError as e:
        logger.error(f"Syntax error in code: {e}")
        # Fallback to regex parsing
        return extract_class_names_regex(code)
    except Exception as e:
        logger.error(f"AST parsing failed: {e}")
        return extract_class_names_regex(code)


def extract_class_names_regex(code: str) -> List[dict]:
    """
    Fallback regex-based class name extraction.

    Args:
        code: Python source code string

    Returns:
        List of dictionaries with class info
    """
    # Pattern to match class definitions with nn.Module
    pattern = r'^class\s+(\w+)\s*\([^)]*nn\.Module[^)]*\)\s*:'
    matches = []

    for lineno, line in enumerate(code.split('\n'), 1):
        match = re.match(pattern, line.strip())
        if match:
            class_name = match.group(1)
            matches.append({
                'name': class_name,
                'bases': ['Module'],
                'lineno': lineno
            })

    return matches


def find_model_class(classes: List[dict], prefer_nn_module: bool = True) -> Optional[str]:
    """
    Find the most likely model class name from extracted classes.

    Args:
        classes: List of class info dictionaries
        prefer_nn_module: Whether to prefer classes inheriting from nn.Module

    Returns:
        Class name string or None
    """
    if not classes:
        return None

    # If only one class, return it
    if len(classes) == 1:
        return classes[0]['name']

    # Prefer classes that inherit from nn.Module or Module
    if prefer_nn_module:
        nn_module_classes = [
            cls for cls in classes
            if any('Module' in base for base in cls['bases'])
        ]
        if len(nn_module_classes) == 1:
            return nn_module_classes[0]['name']
        elif len(nn_module_classes) > 1:
            # Multiple nn.Module classes, return first one
            logger.warning(f"Multiple nn.Module classes found: {[c['name'] for c in nn_module_classes]}")
            return nn_module_classes[0]['name']

    # Fallback: return first class
    logger.warning(f"Multiple classes found, using first: {[c['name'] for c in classes]}")
    return classes[0]['name']


def auto_extract_class_names(torch_code: str, triton_code: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Automatically extract class names from torch and triton code.

    Args:
        torch_code: PyTorch model code
        triton_code: Triton model code

    Returns:
        Tuple of (torch_class_name, triton_class_name)
    """
    torch_classes = extract_class_names(torch_code)
    triton_classes = extract_class_names(triton_code)

    torch_class = find_model_class(torch_classes)
    triton_class = find_model_class(triton_classes)

    logger.info(f"Auto-extracted class names: torch={torch_class}, triton={triton_class}")

    return torch_class, triton_class


def validate_class_names(torch_code: str, triton_code: str,
                        torch_class: str, triton_class: str) -> Tuple[bool, str]:
    """
    Validate that the provided class names exist in the code.

    Args:
        torch_code: PyTorch model code
        triton_code: Triton model code
        torch_class: Expected torch class name
        triton_class: Expected triton class name

    Returns:
        Tuple of (is_valid, error_message)
    """
    torch_classes = [c['name'] for c in extract_class_names(torch_code)]
    triton_classes = [c['name'] for c in extract_class_names(triton_code)]

    if torch_class not in torch_classes:
        return False, f"Torch class '{torch_class}' not found in code. Available: {torch_classes}"

    if triton_class not in triton_classes:
        return False, f"Triton class '{triton_class}' not found in code. Available: {triton_classes}"

    return True, ""
