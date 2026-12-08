#!/usr/bin/env python
"""GUI descriptor module for picasso-workflow.

Module Name: gui.py
Author: Heinrich Grabmayr
Initial Date: August 4, 2024
"""

from __future__ import annotations

from picasso_workflow import util, CONFIG, allow_local_execution
from picasso_workflow import progress as pwprogress
from picasso_workflow.modulespec import MODULE_REGISTRY, Scope
from picasso_workflow.picasso_set.params import (
    docstring as picasso_set_docstring,
)
from picasso_workflow import workflow_references as wfref
from loguru import logger
import subprocess
import os
import re
import shlex
import sys
import getpass
import yaml
import importlib.util

# import pkgutil
# import importlib
import traceback
import functools
import inspect
import textwrap
from picasso_workflow._picasso_api import lib
from PyQt6 import QtWidgets, QtCore, QtGui
from PyQt6.QtCore import Qt, QEvent

try:
    from picasso_workflow._version import __version__ as __GUIVERSION__
except ImportError:
    __GUIVERSION__ = "unknown"

# Number of channels listed inline in a parameter row's per-channel
# summary before it is elided. The tooltip always lists all of them.
_SUMMARY_MAX_CHANNELS = 4

# Parameters whose behaviour/units changed in a release; flagged in the GUI so
# users revisit their values. Keyed (module_name, param_name) -> note. The
# marker auto-hides a few releases after ``changed_in`` (see
# ``_param_flag_active``). ``param_name`` may be a nested sub-parameter (e.g.
# ``align_channels``'s ``max_shift`` lives under ``align_pars``); the test
# suite checks every key still resolves to a rendered descriptor param.
PARAM_CHANGE_FLAGS = {
    ("align_channels", "max_shift"): {
        "changed_in": "0.7.0",
        "message": (
            "Now interpreted in nanometres (picasso 1.0). It was an ambiguous "
            "~pixel value defaulting to 10, so an old '10' meant roughly 10 px "
            "(~1.3 um); 10 now means 10 nm. When unset the default is 500 nm. "
            "Revisit this value."
        ),
    },
    ("fit_csr", "min_dist"): {
        "changed_in": "0.7.0",
        "message": (
            "Now in nanometres (maps to knn_density r_min/r_max). Revisit if "
            "you set a pixel-based value."
        ),
    },
    ("fit_csr", "max_dist"): {
        "changed_in": "0.7.0",
        "message": (
            "Now in nanometres (maps to knn_density r_min/r_max). Revisit if "
            "you set a pixel-based value."
        ),
    },
    ("create_mask2", "dilate_nm"): {
        "changed_in": "0.7.0",
        "message": (
            "Mask erosion/dilation now uses a true Euclidean distance in nm "
            "(was an iteration-based pixel approximation) and no longer erodes "
            "inward from the image border. Eroded/dilated masks differ "
            "slightly, and masks touching the field-of-view edge behave "
            "differently. Revisit if you tuned this."
        ),
    },
    ("refine_mask_by_density", "smoothe_nm"): {
        "changed_in": "0.7.0",
        "message": (
            "Mask erosion/dilation now uses a true Euclidean distance in nm "
            "(was an iteration-based pixel approximation) and no longer erodes "
            "inward from the image border. Eroded/dilated masks differ "
            "slightly, and masks touching the field-of-view edge behave "
            "differently. Revisit if you tuned this."
        ),
    },
}
# Hide a flag this many minor releases after its ``changed_in`` version.
PARAM_FLAG_HORIZON_MINORS = 3


def _param_flag_active(changed_in, current=__GUIVERSION__):
    """Return whether a parameter-change flag should still be shown.

    The marker auto-expires once the running version reaches
    ``PARAM_FLAG_HORIZON_MINORS`` minor releases past ``changed_in`` (patch
    reset to 0; e.g. ``"0.7.0"`` expires at ``"0.10.0"``). The check is
    fail-open: an unknown/unparseable running version keeps the flag showing.

    Parameters
    ----------
    changed_in : str
        The release in which the parameter's behaviour changed (e.g.
        ``"0.7.0"``).
    current : str
        The running version (defaults to the GUI version). ``"unknown"``,
        empty, or unparseable values yield ``True``.

    Returns
    -------
    bool
        ``True`` while the flag should be shown, ``False`` once expired.
    """
    if not current or str(current).lower() == "unknown":
        return True
    try:
        from packaging.version import parse

        cur = parse(str(current).lstrip("v"))
        base = parse(str(changed_in).lstrip("v"))
        major, minor = base.major, base.minor
        expire = parse(f"{major}.{minor + PARAM_FLAG_HORIZON_MINORS}.0")
        return cur < expire
    except Exception:
        # Fail-open: anything unparseable keeps the flag visible.
        return True


def _read_text_safe(path):
    """Read a text file for logging. Returns a sentinel on any failure
    so a logging side-effect can never raise into the caller."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as exc:  # pragma: no cover - defensive
        return f"(could not read {path!r}: {exc!r})"


class ModuleDescriptor(util.AbstractModuleCollection):
    """Module descriptor class that provides GUI-friendly parameter and result
    specifications.

    This class extracts parameter and result information from the standardized
    docstrings to provide structured metadata that can be used by downstream
    GUI applications to create appropriate input elements (text fields,
    dropdowns, number fields, etc.).

    Each method returns a dictionary with 'parameters' and 'results' keys,
    where the values contain GUI-friendly specifications including types,
    ranges, options, and validation rules.

    Usage Example:
        from picasso_workflow.gui import ModuleDescriptor

        # Create descriptor instance
        descriptor = ModuleDescriptor()

        # Get parameter specifications for a module
        specs = descriptor.identify(0, {}, {})

        # Access GUI-friendly metadata
        param_specs = specs['parameters']
        result_specs = specs['results']

        # Use in GUI framework to automatically generate input widgets
        for param_name, param_info in param_specs.items():
            widget_type = param_info['type']
            is_required = param_info.get('required', False)
            description = param_info.get('description', '')

            if widget_type == 'file':
                # Create file browser widget
                widget = create_file_browser(
                    extensions=param_info.get('extensions', []),
                    mode=param_info.get('mode', 'open'),  # 'open' or 'save'
                    required=is_required,
                    tooltip=description
                )

            elif widget_type == 'int':
                # Create number input widget
                widget = create_number_input(
                    min_val=param_info.get('min'),
                    max_val=param_info.get('max'),
                    step=param_info.get('step', 1),
                    default=param_info.get('default'),
                    required=is_required,
                    tooltip=description
                )

            elif widget_type == 'float':
                # Create decimal number input widget
                widget = create_float_input(
                    min_val=param_info.get('min'),
                    max_val=param_info.get('max'),
                    default=param_info.get('default'),
                    required=is_required,
                    tooltip=description
                )

            elif widget_type == 'str' and 'options' in param_info:
                # Create dropdown/combobox widget
                widget = create_dropdown(
                    options=param_info['options'],
                    default=param_info.get('default'),
                    required=is_required,
                    tooltip=description
                )

            elif widget_type == 'str':
                # Create text input widget
                widget = create_text_input(
                    multiline=param_info.get('multiline', False),
                    default=param_info.get('default', ''),
                    required=is_required,
                    tooltip=description
                )

            elif widget_type == 'bool':
                # Create checkbox widget
                widget = create_checkbox(
                    default=param_info.get('default', False),
                    required=is_required,
                    tooltip=description
                )

            elif widget_type == 'list':
                # Create list editor widget
                element_type = param_info.get('element_type', 'str')
                widget = create_list_editor(
                    element_type=element_type,
                    min_items=param_info.get('min_items', 0),
                    max_items=param_info.get('max_items'),
                    required=is_required,
                    tooltip=description
                )

            elif widget_type == 'dict':
                # Create nested parameter group
                properties = param_info.get('properties', {})
                widget = create_parameter_group(
                    properties=properties,
                    collapsible=True,
                    required=is_required,
                    tooltip=description
                )

            elif widget_type == 'tuple':
                # Create tuple input widget
                length = param_info.get('length', 2)
                element_type = param_info.get('element_type', 'float')
                widget = create_tuple_input(
                    length=length,
                    element_type=element_type,
                    min_val=param_info.get('min'),
                    max_val=param_info.get('max'),
                    default=param_info.get('default'),
                    required=is_required,
                    tooltip=description
                )

            elif isinstance(widget_type, list):
                # Handle union types (multiple acceptable types)
                widget = create_union_input(
                    types=widget_type,
                    default_type=widget_type[0],
                    required=is_required,
                    tooltip=description
                )

            # Add widget to form with proper layout
            form.add_widget(param_name, widget, required=is_required)

        # Validation example
        def validate_parameters(param_values):
            errors = []
            for param_name, param_info in param_specs.items():
                value = param_values.get(param_name)

                # Check required parameters
                if param_info.get('required', False) and value is None:
                    errors.append(f"{param_name} is required")
                    continue

                if value is not None:
                    # Type validation
                    expected_type = param_info['type']
                    if not validate_type(value, expected_type):
                        errors.append(
                        f"{param_name} must be of type {expected_type}")

                    # Range validation for numbers
                    if expected_type in ['int', 'float']:
                        min_val = param_info.get('min')
                        max_val = param_info.get('max')
                        if min_val is not None and value < min_val:
                            errors.append(f"{param_name} must be >= {min_val}")
                        if max_val is not None and value > max_val:
                            errors.append(f"{param_name} must be <= {max_val}")

                    # Option validation for dropdowns
                    if (
                        'options' in param_info
                        and value not in param_info['options']
                    ):
                        errors.append(
                            f"{param_name} must be one "
                            + f"of {param_info['options']}")

            return errors

        # Result handling example
        def handle_results(result_values):
            for result_name, result_info in result_specs.items():
                result_type = result_info['type']
                description = result_info.get('description', '')

                if result_name in result_values:
                    value = result_values[result_name]

                    if (
                        result_type == 'str'
                        and result_name.endswith('_filepath')
                    ):
                        # Handle file outputs - could open, display, or link
                        display_file_result(value, description)

                    elif result_type in ['int', 'float']:
                        # Handle numeric results - display in status or plot
                        display_numeric_result(result_name, value, description)

                    elif result_type == 'numpy.ndarray':
                        # Handle array results - could plot or save
                        display_array_result(result_name, value, description)

                    elif result_type == 'dict':
                        # Handle complex results - could create summary table
                        display_dict_result(result_name, value, description)

    Type Specifications:
        The parameter and result specifications use the following type system:

        Basic Types:
            - 'str': String input (text field or dropdown if options provided)
            - 'int': Integer input (number field with step=1)
            - 'float': Decimal input (number field with decimal precision)
            - 'bool': Boolean input (checkbox)

        Complex Types:
            - 'file': File path input (file browser with extension filtering)
            - 'list': List input (dynamic list editor)
            - 'dict': Dictionary input (nested parameter group)
            - 'tuple': Fixed-length sequence (tuple editor)
            - 'numpy.ndarray': Array data (not for input, results only)

        Union Types:
            - ['type1', 'type2']: Multiple acceptable types
                (union input widget)

        Attributes
        ----------
        - 'required': bool - Whether parameter is mandatory
        - 'default': any - Default value for parameter
        - 'min', 'max': number - Range constraints for numeric types
        - 'step': number - Step size for numeric inputs
        - 'options': list - Valid choices for dropdown selection
        - 'extensions': list - File extensions for file inputs
        - 'mode': str - File dialog mode ('open' or 'save')
        - 'multiline': bool - Multi-line text input
        - 'length': int - Fixed length for tuples
        - 'element_type': str - Type of list/tuple elements
        - 'properties': dict - Sub-parameters for nested dictionaries
        - 'description': str - Human-readable description for tooltips
    """

    def __init__(self):
        super().__init__()

    def get_module_names(self):
        """Get a list of all available module names.

        Returns a list of all method names that correspond to workflow modules,
        excluding internal methods like __init__ and this method itself.

        Returns
        -------
        list of str: List of module names that can be used in workflows.
            These correspond to all the abstract methods implemented from
            AbstractModuleCollection.

        Examples
        --------
        descriptor = ModuleDescriptor()
        modules = descriptor.get_module_names()
        print(f"Available modules: {modules}")
        # Output: ['dummy_module', 'analysis_documentation',
                   'convert_zeiss_movie', ...]

        # Use in GUI to populate module selection dropdown
        module_dropdown.add_items(modules)

        # Get specifications for a specific module
        selected_module = 'identify'
        if selected_module in modules:
            specs = getattr(descriptor, selected_module)(0, {}, {})
            param_specs = specs['parameters']
            result_specs = specs['results']
        """
        # Get all methods of this class
        all_methods = [
            method for method in dir(self) if callable(getattr(self, method))
        ]

        # Filter out private methods, special methods, and non-module methods
        excluded_methods = {
            "__init__",
            "get_module_names",
            "get_docstring",
            "__class__",
            "__delattr__",
            "__dict__",
            "__dir__",
            "__doc__",
            "__eq__",
            "__format__",
            "__ge__",
            "__getattribute__",
            "__gt__",
            "__hash__",
            "__init_subclass__",
            "__le__",
            "__lt__",
            "__module__",
            "__ne__",
            "__new__",
            "__reduce__",
            "__reduce_ex__",
            "__repr__",
            "__setattr__",
            "__sizeof__",
            "__str__",
            "__subclasshook__",
            "__weakref__",
        }

        # Get module methods
        # (exclude private/special methods and utility methods)
        module_methods = [
            method
            for method in all_methods
            if not method.startswith("_") and method not in excluded_methods
        ]

        # picasso-set modules are registry-backed (resolved via __getattr__),
        # not methods of this class
        module_methods += [
            name
            for name, spec in MODULE_REGISTRY.items()
            if spec.module_set == "picasso"
        ]

        # Sort alphabetically for consistent ordering
        return sorted(module_methods)

    def get_docstring(self, module):
        """Reads and returns the docstring of a module"""
        fun = getattr(self, module)
        return fun.__doc__

    def __getattr__(self, name):
        """Resolve picasso-set module names to their registry-backed specs.

        The picasso-set modules have no hand-written descriptor methods;
        their ``(parameters_spec, results_spec)`` tuples live in
        ``ModuleSpec.params``. Any registry-listed picasso-set name resolves
        to a zero-argument callable returning that tuple (with the GUI
        docstring attached), exactly like the descriptor methods. Everything
        else raises ``AttributeError`` as usual (``__getattr__`` is only
        consulted after normal lookup fails).
        """
        if not name.startswith("_"):
            spec = MODULE_REGISTRY.get(name)
            if spec is not None and spec.module_set == "picasso":

                def describe():
                    return spec.params

                describe.__name__ = name
                describe.__doc__ = picasso_set_docstring(name)
                return describe
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def dummy_module(self):
        """A module that does nothing, for quickly removing
        modules in a workflow without having to renumber the
        following result idcs. Only for workflow debugging,
        remove when done.

        Parameters
        ----------
        i : int
            The index of the module in the workflow
        parameters : dict
            Required keys: (none)
            Optional keys: (none)
        results : dict
            Automatic keys (provided by decorator):
                start time : str
                    Module execution start timestamp
                end time : str
                    Module execution end timestamp
                duration : float
                    Module execution duration in seconds
                folder : str
                    Output folder for module results

        Returns
        -------
        parameters : dict
            Input parameters (unchanged)
        results : dict
            Input results (unchanged)
        """
        parameters_spec = {}

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
        }

        return parameters_spec, results_spec

    def plugin(self):
        """Call an installed, enabled picasso API plugin export.

        Parameters
        ----------
        parameters : dict
            Required keys:
                api_name : str
                    Name of the PICASSO_API export to call.
            Optional keys:
                kwargs : dict
                    Keyword arguments passed verbatim to the callable.
                inject : list
                    Workflow state to pass as keyword arguments
                    (``locs``/``info``/``movie``).

        Returns
        -------
        parameters : dict
            as input, unchanged
        results : dict
            updated with plugin_api_name, plugin_callable, injected and
            (depending on the callable's return) plugin_report, plugin_files
            and plugin_result.
        """
        parameters_spec = {
            "api_name": {
                "type": "str",
                "required": True,
                "description": "Name of the PICASSO_API export to call.",
            },
            "kwargs": {
                "type": "dict",
                "required": False,
                "description": "Keyword arguments passed to the callable.",
            },
            "inject": {
                "type": "list",
                "element_type": "str",
                "required": False,
                "description": (
                    "Workflow state to pass as keyword arguments "
                    "(locs/info/movie)."
                ),
            },
        }

        results_spec = {
            "plugin_api_name": {
                "type": "str",
                "description": "The PICASSO_API export that was called.",
            },
            "plugin_callable": {
                "type": "str",
                "description": "Module and name of the resolved callable.",
            },
            "injected": {
                "type": "list",
                "element_type": "str",
                "description": "Workflow state injected into the call.",
            },
            "plugin_report": {
                "type": "str",
                "description": "Report content returned by the plugin.",
            },
            "plugin_files": {
                "type": "list",
                "element_type": "str",
                "description": "Output files reported by the plugin.",
            },
            "plugin_result": {
                "type": "dict",
                "description": "Remaining values returned by the plugin.",
            },
        }

        return parameters_spec, results_spec

    def analysis_documentation(self):
        """This module documents where and how analysis is being performed

        Parameters
        ----------
        parameters : dict
            This module does not use any parameters

        Returns
        -------
        parameters : dict
            as input, unchanged
        results : dict
            the analysis results, updated with:
                picasso version : str
                    version of picasso library used
                picasso-workflow version : str
                    version of picasso-workflow
                Architecture : str
                    machine architecture
                OS : str
                    operating system
                host : str
                    hostname of machine
                processor : str
                    processor information
                CPU Frequency [MHz] : float
                    current CPU frequency
                CPU cores : int
                    number of CPU cores
                Memory total [GB] : int
                    total system memory in GB
                Memory available [GB] : int
                    available system memory in GB
                GPU : str
                    GPU name or "N/A"
                GPU memory [GB] : int
                    GPU memory in GB or 0 if no GPU
        """
        parameters_spec = {}

        results_spec = {
            "picasso version": {
                "type": "str",
                "description": "version of picasso library used",
            },
            "picasso-workflow version": {
                "type": "str",
                "description": "version of picasso-workflow",
            },
            "Architecture": {
                "type": "str",
                "description": "machine architecture",
            },
            "OS": {
                "type": "str",
                "description": "operating system",
            },
            "host": {
                "type": "str",
                "description": "hostname of machine",
            },
            "processor": {
                "type": "str",
                "description": "processor information",
            },
            "CPU Frequency [MHz]": {
                "type": "float",
                "description": "current CPU frequency",
            },
            "CPU cores": {
                "type": "int",
                "description": "number of CPU cores",
            },
            "Memory total [GB]": {
                "type": "int",
                "description": "total system memory in GB",
            },
            "Memory available [GB]": {
                "type": "int",
                "description": "available system memory in GB",
            },
            "GPU": {
                "type": "str",
                "description": "GPU name or N/A",
            },
            "GPU memory [GB]": {
                "type": "int",
                "description": "GPU memory in GB or 0 if no GPU",
            },
        }

        return parameters_spec, results_spec

    def convert_zeiss_movie(self):
        """Converts a DNA-PAINT movie into .raw, as supported by picasso.

        Parameters
        ----------
        parameters : dict
            necessary items:
                filepath : str
                    the czi file name to load.
            optional items:
                filename_raw : str
                    the raw file name to write to
                info : dict, information as used by picasso

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results, updated with:
                filepath_raw : str
                    full path to the output raw file
                filename_raw : str
                    name of the output raw file
        """
        parameters_spec = {
            "filepath": {
                "type": "path",
                "description": "the czi file name to load",
                "extensions": [".czi"],
                "required": True,
            },
            "filename_raw": {
                "type": "str",
                "description": "the raw file name to write to",
                "required": False,
            },
            "info": {
                "type": "dict",
                "description": "information as used by picasso",
                "required": False,
            },
        }

        results_spec = {
            "filepath_raw": {
                "type": "str",
                "description": "full path to the output raw file",
            },
            "filename_raw": {
                "type": "str",
                "description": "name of the output raw file",
            },
        }

        return parameters_spec, results_spec

    def load_dataset_movie(self):
        """Loads a DNA-PAINT dataset in a format supported by picasso.

        Loads DNA-PAINT movie data and metadata into memory for subsequent
        analysis. Optionally creates sample movies and loads camera
        configuration. The data is saved in self.movie and self.info.

        Parameters
        ----------
        i : int
            The index of the module in the workflow
        parameters : dict
            Required keys:
                filename : str
                    Path to the movie file to load
            Optional keys:
                sample_movie : dict
                    Parameters for creating a subsampled movie
                load_camera_info : bool
                    Whether to load camera configuration from
                    picasso.CONFIG
        results : dict
            Automatic keys (provided by decorator):
                start time : str
                    Module execution start timestamp
                end time : str
                    Module execution end timestamp
                duration : float
                    Module execution duration in seconds
                folder : str
                    Output folder for module results
                folder : str
                    Output folder for generated files
            Results updated with:
                picasso version : str
                    Version of picasso library used
                movie.shape : tuple
                    Movie dimensions (frames, width, height)
                sample_movie : dict
                    Results from subsampled movie creation (if requested)

        Returns
        -------
        parameters : dict
            Input parameters, potentially modified (sample_movie paths
            updated)
        results : dict
            Input results with added movie information and metadata
        """
        parameters_spec = {
            "filename": {
                "type": "path",
                "description": (
                    "Path to the movie file to load. Defaults to the "
                    "per-channel 'filepath' column of the tile parameters"
                ),
                "extensions": [".raw", ".tif", ".tiff", ".ome.tif"],
                "default": ("$$map", "filepath"),
                "required": True,
            },
            "sample_movie": {
                "type": "dict",
                "description": "Parameters for creating a subsampled movie",
                "required": False,
                "properties": {
                    "filename": {
                        "type": "str",
                        "description": "Output filename for sample movie",
                        "default": "selected_frames.mp4",
                    },
                    "n_sample": {
                        "type": "int",
                        "description": "Number of frames to sample",
                        "unit": "frames",
                        "min": 1,
                        "default": 40,
                    },
                    "max_quantile": {
                        "type": "float",
                        "description": "max quantile for display",
                        "min": 0,
                        "max": 1,
                        "default": 0.9998,
                    },
                    "fps": {
                        "type": "float",
                        "description": "frames per second for replay of \
                            subsampled movie",
                        "min": 1,
                        "max": 100,
                        "default": 2,
                    },
                },
            },
            "load_camera_info": {
                "type": "bool",
                "description": (
                    "Whether to load camera configuration from "
                    + "picasso.CONFIG"
                ),
                "required": False,
                "default": False,
            },
            "stage_to_local": {
                "type": "bool",
                "description": (
                    "Copy the movie to node-local scratch ($TMPDIR) before "
                    "loading, so identify/localize read frames locally "
                    "instead of over the network filesystem. Recommended for "
                    "large movies on a slow/edgy shared filesystem."
                ),
                "required": False,
                "default": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for generated files",
            },
            "picasso version": {
                "type": "str",
                "description": "Version of picasso library used",
            },
            "movie.shape": {
                "type": "tuple",
                "description": "Movie dimensions (frames, width, height)",
                "length": 3,
                "element_type": "int",
            },
            "sample_movie": {
                "type": "dict",
                "description": (
                    "Results from subsampled movie creation (if requested)"
                ),
                "required": False,
            },
            "sample_movie, sample_frame_idx": {
                "type": "str",
                "description": ("sample movie frame indices"),
                "required": False,
            },
        }

        return parameters_spec, results_spec

    def load_dataset_localizations(self):
        """Loads a DNA-PAINT dataset in a format supported by picasso.
        The data is saved in
            self.locs
            self.info

        Parameters
        ----------
        parameters : dict
            necessary items:
                filename : str
                    the (main) file name to load. This can be image files,
                    or hdf5.

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results, updated with:
                picasso version : str
                    version of picasso library used
                nlocs : int
                    number of localizations loaded
        """
        parameters_spec = {
            "filename": {
                "type": "str",
                "description": "the (main) file name to load. This can be \
                    image files, or hdf5",
                "extensions": [".hdf5", ".h5"],
                "required": True,
            },
        }

        results_spec = {
            "picasso version": {
                "type": "str",
                "description": "version of picasso library used",
            },
            "nlocs": {
                "type": "int",
                "description": "number of localizations loaded",
                "min": 0,
            },
        }

        return parameters_spec, results_spec

    def identify(self):
        """Identifies localizations in a loaded dataset.

        Identifies potential localization sites in the loaded movie using
        net gradient thresholding. Optionally performs automatic net gradient
        detection and creates identification vs frame plots.
        The data is saved in self.identifications.

        Parameters
        ----------
        i : int
            The index of the module in the workflow
        parameters : dict
            Required keys:
                box_size : int
                    Size of the detection box in pixels
                min_gradient : float
                    Minimum net gradient threshold for detection
                    (required unless auto_netgrad is provided)
            Optional keys:
                auto_netgrad : dict
                    Parameters for automatic net gradient detection:
                        box_size : int
                            Box size for auto detection
                        frame_numbers : list or int
                            Frame range for analysis
                        filename : str
                            Output filename for auto-detection plot
                        start_ng : float
                            Starting net gradient value
                        zscore : float
                            Z-score threshold for detection
                        bins : int
                            Number of histogram bins
                ids_vs_frame : dict
                    Parameters for plotting identifications vs time:
                        filename : str
                            Output filename for plot
        results : dict
            Automatic keys (provided by decorator):
                start time : str
                    Module execution start timestamp
                end time : str
                    Module execution end timestamp
                duration : float
                    Module execution duration in seconds
                folder : str
                    Output folder for module results
                folder : str
                    Output folder for generated files
            Results updated with:
                num_identifications : int
                    Total number of identifications found
                auto_netgrad : dict
                    Results from automatic net gradient detection (if
                    requested)
                ids_vs_frame : dict
                    Results from identifications vs frame analysis (if
                    requested)

        Returns
        -------
        parameters : dict
            Input parameters, potentially with updated min_gradient
        results : dict
            Input results with identification statistics and optional plots
        """
        parameters_spec = {
            "box_size": {
                "type": "int",
                "description": "Size of the detection box in pixels",
                "unit": "px",
                "min": 3,
                "max": 21,
                "step": 2,
                "default": 7,
                "required": True,
            },
            "min_gradient": {
                "type": "float",
                "description": "Minimum net gradient threshold for detection",
                "min": 0.0,
                "max": 100000.0,
                "default": 20000,
                "required": True,
                "note": "Required unless auto_netgrad is provided",
            },
            "auto_netgrad": {
                "type": "dict",
                "description": (
                    "Parameters for automatic net gradient detection"
                ),
                "required": False,
                "properties": {
                    "box_size": {
                        "type": "int",
                        "description": "Box size for auto detection",
                        "min": 3,
                        "max": 21,
                        "step": 2,
                        "default": 7,
                    },
                    "frame_numbers": {
                        "type": ["list", "int"],
                        "description": "Frame range for analysis",
                        "default": 40,
                    },
                    "filename": {
                        "type": "str",
                        "description": (
                            "Output filename for auto-detection plot"
                        ),
                        "default": "auto-id.png",
                    },
                    "start_ng": {
                        "type": "float",
                        "description": "Starting net gradient value",
                        "min": -10000.0,
                        "default": -3000,
                    },
                    "zscore": {
                        "type": "float",
                        "description": "Z-score threshold for detection",
                        "min": 0.0,
                        "default": 2.0,
                    },
                    "bins": {
                        "type": "int",
                        "description": "Number of histogram bins",
                        "min": 10,
                        "max": 1000,
                        "default": 100,
                    },
                },
            },
            "ids_vs_frame": {
                "type": "dict",
                "description": (
                    "Parameters for plotting identifications vs time (dict)"
                ),
                "required": False,
                "properties": {
                    "filename": {
                        "type": "str",
                        "description": "Output filename for plot",
                    }
                },
                "default": "{'filename': 'ids_vs_frame.png'}",
            },
            "identify_parallel": {
                "type": "bool",
                "description": "Run identification on multiple cores.",
                "default": True,
                "required": False,
            },
            "temporal_median_window": {
                "type": "int",
                "description": "Window (frames) of the picasso 0.11 temporal-"
                "median background filter applied before spot detection. "
                "0 (or 1) disables it; >= 2 to filter. Re-tune min_gradient "
                "when enabling.",
                "unit": "frames",
                "min": 0,
                "required": False,
            },
            "temporal_median_stride": {
                "type": "int",
                "description": "Stride (frames) for the temporal-median "
                "filter. Only used when the window is >= 2.",
                "unit": "frames",
                "min": 0,
                "required": False,
            },
            "gaussian_filter_sigma": {
                "type": "float",
                "description": "Sigma of a spatial Gaussian pre-filter for "
                "spot detection. 0 disables it.",
                "min": 0.0,
                "required": False,
            },
            "roi": {
                "type": "list",
                "description": "One or more rectangular ROIs to restrict "
                "detection to.",
                "required": False,
            },
            "frame_bounds": {
                "type": "list",
                "description": "One or more (start, end) frame ranges to "
                "detect within.",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for generated files",
            },
            "num_identifications": {
                "type": "int",
                "description": "Total number of identifications found",
                "min": 0,
            },
            "auto_netgrad": {
                "type": "dict",
                "description": (
                    "Results from automatic net gradient detection"
                    + " (if requested)"
                ),
                "required": False,
            },
            "ids_vs_frame": {
                "type": "dict",
                "description": (
                    "Results from identifications vs frame analysis"
                    + " (if requested)"
                ),
                "required": False,
            },
        }

        return parameters_spec, results_spec

    def localize(self):
        """Localizes Spots previously identified.
        The data is saved in
            self.locs

        Parameters
        ----------
        i : int
            the module index in the protocol
        parameters : dict
            necessary items:
                box_size : as always
                fit_parallel : bool
                    whether to fit on multiple cores
            optional items:
                fitting_method : str
                    picasso 0.11 fitting model (gausslq (default), gaussmle,
                    rotated/spherical variants, spline, or -gpu counterparts)
                spline_calibration : str or dict
                    spline-PSF calibration (path or dict); required for the
                    spline methods, which yield z directly
                camera_calibration : str or dict
                    per-pixel sCMOS camera calibration (path or dict)
                eps : float
                    fitter convergence criterion
                max_it : int
                    maximum number of fit iterations
                locs_vs_frame : dict
                    for plotting locs vs time
                    items correspond to arguments of _plot_locs_vs_frame
                save_locs : dict
                    if saving localizations is requested.
                    Items correpsond to arguments of save_locs
        results : dict
            the results dict, created by the module_decorator

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results, updated with:
                locs_vs_frame : dict
                    plot results if locs_vs_frame parameter was provided
                locs_columns : list
                    list of column names in the localizations array
        """
        parameters_spec = {
            "box_size": {
                "type": "int",
                "description": "as always",
                "min": 3,
                "max": 21,
                "step": 2,
                "default": 7,
                "required": True,
            },
            "fit_parallel": {
                "type": "bool",
                "description": "whether to fit on multiple cores",
                "default": False,
                "required": True,
            },
            "fitting_method": {
                "type": "str",
                "description": "picasso 0.11 fitting model. GPU is applied "
                "automatically for the gausslq/gaussmle/spline bases when a "
                "GPU fitter is configured; pick a -gpu variant explicitly for "
                "the rotated/spherical models. The 'spline' methods require "
                "spline_calibration and yield z (3D) directly.",
                "options": [
                    "gausslq",
                    "gaussmle",
                    "gausslq-rotated",
                    "gausslq-spherical",
                    "gaussmle-rotated",
                    "gaussmle-spherical",
                    "gausslq-gpu",
                    "gaussmle-gpu",
                    "gausslq-rotated-gpu",
                    "gausslq-spherical-gpu",
                    "gaussmle-rotated-gpu",
                    "gaussmle-spherical-gpu",
                    "spline",
                    "spline-mle",
                    "spline-gpu",
                    "spline-mle-gpu",
                    "avg",
                ],
                "default": "gausslq",
                "required": False,
            },
            "spline_calibration": {
                "type": "path",
                "description": "Path to a picasso spline-PSF calibration "
                "file. Required for the 'spline' fitting methods; the spline "
                "fit then yields z (3D) directly. (May also be supplied as a "
                "dict programmatically.)",
                "required": False,
                "visible_if": {
                    "fitting_method": [
                        "spline",
                        "spline-mle",
                        "spline-gpu",
                        "spline-mle-gpu",
                    ]
                },
            },
            "camera_calibration": {
                "type": "path",
                "description": "Path to a picasso per-pixel sCMOS camera "
                "calibration file (offset/gain/variance). (May also be a "
                "dict.)",
                "required": False,
            },
            "eps": {
                "type": "float",
                "description": "Fitter convergence criterion. 0 (or omit) uses "
                "picasso's per-method default.",
                "min": 0.0,
                "required": False,
            },
            "max_it": {
                "type": "int",
                "description": "Maximum number of fit iterations. 0 (or omit) "
                "uses picasso's per-method default.",
                "min": 0,
                "required": False,
            },
            "locs_vs_frame": {
                "type": "dict",
                "description": "Dictionary for plotting locs vs time. e.g."
                "{'filename': 'locsvsframe.png'}",
                "default": "{'filename': 'locsvsframe.png'}",
                "required": False,
            },
            # "save_locs": {
            #     "type": "dict",
            #     "description": "if saving localizations is requested. Items \
            #         correpsond to arguments of save_locs",
            #     "required": False,
            # },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "locs_vs_frame": {
                "type": "dict",
                "description": "plot results if locs_vs_frame parameter was \
                    provided",
            },
            "locs_columns": {
                "type": "list",
                "description": "list of column names in the localizations \
                    array",
            },
        }

        return parameters_spec, results_spec

    def zfit(self):
        """Fits z positions to previously localized spots.

        Parameters
        ----------
        i : int
            the module index in the protocol
        parameters : dict
            necessary items:
                magnification_factor : float
                    the magnification factor for z calibration
            optional items:
                fp_calibration : str
                    filepath to the 3D calibration yaml file
                    if not given
                save_locs : dict
                    if saving localizations is requested.
                    Items correpsond to arguments of save_locs
        results : dict
            the results dict, created by the module_decorator

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results
        """
        parameters_spec = {
            "magnification_factor": {
                "type": "float",
                "description": "The magnification factor to compensate stage scanning "
                "calibration vs in-sample measurement.",
                "default": 0.79,
                "min": 0,
                "max": 1e6,
                "required": True,
            },
            "fp_calibration": {
                "type": "path",
                "description": "The calibration file path to use. If not given, the filepath"
                "from config is loaded for the microscope and emission wavelength. "
                "Keep in mind this must be a path on the cluster for now"
                " (i.e. /fs/mpib/pool-miblab5/... instead of /Volumes/pool...)",
                "default": "",
                "required": False,
            },
            "fitting_method": {
                "type": "str",
                "description": "2D fitter the localizations came from; used "
                "by picasso 0.11 to compute the axial localization precision. "
                "'auto' (default) infers it from the localize step's recorded "
                "method; override with gausslq/gaussmle if needed.",
                "options": ["auto", "gausslq", "gaussmle"],
                "default": "auto",
                "required": False,
            },
            "gpu": {
                "type": "bool",
                "description": "Fit the z coordinates on a CUDA-capable GPU.",
                "default": False,
                "required": False,
            },
            "filter": {
                "type": "int",
                "description": "picasso z-fit RMSD filter (0 = no filtering, "
                "the default here; 2 = picasso's own default).",
                "options": [0, 2],
                "default": 0,
                "required": False,
            },
            # "save_locs": {
            #     "type": "dict",
            #     "description": "if saving localizations is requested. Items \
            #         correpsond to arguments of save_locs",
            #     "required": False,
            # },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "fp_calibration": {
                "type": "str",
                "description": "The calibration file path used",
            },
            "fp_calibration_fig": {
                "type": "str",
                "description": "The calibration graph copied to the results folder",
            },
        }

        return parameters_spec, results_spec

    def load_picassoconfig(self):
        """
        Loads a specific picasso configuration file, as opposed to the default
        version residing in the picasso installation folder.

        Parameters
        ----------
        i : int
            the module index in the protocol
        parameters : dict
            necessary items:
                fp_config : str
                    filepath to a config file.
        results : dict
            the results dict, created by the module_decorator

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results, updated with:
        """
        parameters_spec = {
            "fp_config": {
                "type": "path",
                "description": "Filepath to a specific picasso config. "
                "Keep in mind this must be a path on the cluster for now"
                " (i.e. /fs/mpib/pool-miblab5/... instead of /Volumes/pool...)",
                "required": True,
            },
            # "save_locs": {
            #     "type": "dict",
            #     "description": "If saving localizations is requested. Items \
            #         correpsond to arguments of save_locs",
            #     "required": False,
            # },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
        }

        return parameters_spec, results_spec

    def export_brightfield(self):
        """Opens a single-plane tiff image and saves it to png with
        contrast adjustment.

        Parameters
        ----------
        i : int
            the module index in the protocol
        parameters : dict
            necessary items:
                filepath : str or list of str or dict
                    the tiff file(s) to load. The converted file(s) will
                    have the same name, but with .png extension
                    if dict: keys are labels
            optional items:
                min_quantile : float, default: 0
                    the quantile below which pixels are shown black
                max_quantile : float, default: 1
                    the quantile above which pixels are shown white
        results : dict
            the results dict, created by the module_decorator

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results, updated with:
                labeled filepaths : dict
                    keys : labels
                    values : filepaths
                success : bool
                    whether the export was successful
        """
        parameters_spec = {
            "filepath": {
                "type": ["str", "list", "dict"],
                "description": "the tiff file(s) to load. The converted \
                    file(s) will have the same name, but with .png extension. \
                    If dict: keys are labels",
                "extensions": [".tif", ".tiff"],
                "required": True,
            },
            "min_quantile": {
                "type": "float",
                "description": "the quantile below which pixels are shown \
                    black",
                "min": 0.0,
                "max": 1.0,
                "default": 0,
                "required": False,
            },
            "max_quantile": {
                "type": "float",
                "description": "the quantile above which pixels are shown \
                    white",
                "min": 0.0,
                "max": 1.0,
                "default": 1,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "labeled filepaths": {
                "type": "dict",
                "description": "keys : labels, values : filepaths",
            },
            "success": {
                "type": "bool",
                "description": "whether the export was successful",
            },
            # "keys": {
            #     # TODO: Add type, description, min, max, default, required, step, extensions, properties
            #     # Hint: type appears to be labels
            # },
            # "values": {
            #     # TODO: Add type, description, min, max, default, required, step, extensions, properties
            #     # Hint: type appears to be filepaths
            # },
        }

        return parameters_spec, results_spec

    def render(self):
        """Renders localizations on the whole field of view, and on
        a zoom in around the center of mass of localizations.

        Parameters
        ----------
        i : int
            the module index in the protocol
        parameters : dict
            optional items:
                ctrmass_fov_nm : Field of view of the zoom in rendering
                    around the center of mass in nm
                fullfov_pixelsize : The rendered pixel size [nm] of the
                    full FOV rendering
                ctrmass_pixelsize : The rendered pixel size [nm] of the
                    zoom in rendering around the center of mass
                ctrmass_blur_method : Blur method
                ctrmass_min_blur_width : min blur with
                ctrmass_ang : angle
        results : dict
            the results dict, created by the module_decorator

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results, updated with:
                fp_scene_fullfov : str
                    filepath to full FOV rendering
                fp_scene_ctrmass : str
                    filepath to center of mass zoom rendering (conditional,
                    only if ctrmass_fov_nm provided)
        """
        parameters_spec = {
            "ctrmass_fov_nm": {
                "type": "float",
                "description": "Field of view of the zoom in rendering around \
                    the center of mass in nm",
                "unit": "nm",
                "min": 0,
                "default": 10000,
                "required": False,
            },
            "fullfov_pixelsize": {
                "type": "float",
                "description": "The rendered pixel size [nm] of the full FOV \
                    rendering",
                "unit": "nm",
                "min": 0,
                "default": 130,
                "required": False,
            },
            "ctrmass_pixelsize": {
                "type": "float",
                "description": "The rendered pixel size [nm] of the zoom in \
                    rendering around the center of mass",
                "unit": "nm",
                "min": 0,
                "default": 100,
                "required": False,
            },
            "ctrmass_blur_method": {
                "type": "str",
                "description": "Blur method",
                "options": ["gaussian", "gaussian_iso", "smooth", "convolve"],
                "required": False,
            },
            "ctrmass_min_blur_width": {
                "type": "float",
                "description": "min blur with",
                "min": 0,
                "required": False,
            },
            "ctrmass_ang": {
                "type": "float",
                "description": "angle",
                "required": False,
            },
            "generate_active_rois": {
                "type": "bool",
                "description": "Whether to generate density-driven active site zoom-in previews next to the overview image",
                "default": True,
                "required": False,
            },
            "n_active_rois": {
                "type": "int",
                "description": "Number of high-density active sites (ROIs) to generate",
                "min": 1,
                "max": 25,
                "default": 4,
                "required": False,
            },
            "colormap": {
                "type": "str",
                "description": "Colormap of the generated images",
                "options": ["magma", "hot", "inferno", "viridis", "gray"],
                "default": "magma",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "fp_scene_fullfov": {
                "type": "str",
                "description": "filepath to full FOV rendering",
            },
            "fp_scene_fullfov_unmarked": {
                "type": "str",
                "description": "filepath to full FOV rendering without outlines",
            },
            "fp_scene_ctrmass": {
                "type": "str",
                "description": "filepath to center of mass zoom rendering \
                    (conditional, only if ctrmass_fov_nm provided)",
            },
            "fp_scene_rois": {
                "type": "list",
                "description": "list of filepaths to the density-driven active site Zoom-In previews",
            },
        }

        return parameters_spec, results_spec

    def undrift_rcc(self):
        """Undrifts localized data using redundant cross correlation.
        drift is saved in
        self.drift

        Parameters
        ----------
        i : int
            the module index in the protocol
        parameters : dict
            necessary items:
                segmentation : int
                    the number of frames segmented for RCC
            optional items:
                max_iter_segmentations : int, default: 3
                    maximum number of iterations to adaptively increase
                    segmentation if RCC fails
                filename : str
                    the drift txt file name
        results : dict
            the results dict, created by the module_decorator

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
            Note: dimensions parameter is set to ['x', 'y'] by this module
        results : dict
            the analysis results, updated with:
                success : bool
                    whether undrifting was successful
                message : str
                    error or warning messages if any
                filepath_driftfile : str
                    filepath to drift txt file (conditional, only if
                    undrifting succeeded)
                filepath_plot : str
                    filepath to drift plot png (conditional, only if
                    undrifting succeeded)
        """
        parameters_spec = {
            "segmentation": {
                "type": "int",
                "description": "the number of frames segmented for RCC",
                "unit": "frames",
                "min": 2,
                "max": 1000,
                "default": 50,
                "required": True,
            },
            "max_iter_segmentations": {
                "type": "int",
                "description": "maximum number of iterations to adaptively \
                    increase segmentation if RCC fails",
                "min": 1,
                "max": 10,
                "default": 3,
                "required": False,
            },
            "filename": {
                "type": "str",
                "description": "the drift txt file name",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "success": {
                "type": "bool",
                "description": "whether undrifting was successful",
            },
            "message": {
                "type": "str",
                "description": "error or warning messages if any",
            },
            "filepath_driftfile": {
                "type": "str",
                "description": "filepath to drift txt file (conditional, \
                only if undrifting succeeded)",
            },
            "filepath_plot": {
                "type": "str",
                "description": "filepath to drift plot png (conditional, \
                only if undrifting succeeded)",
            },
        }

        return parameters_spec, results_spec

    def undrift_aim(self):
        """Unrift localized data using the AIM algorithm
        drift is saved in
        self.drift

        Parameters
        ----------
        i : int
            the module index in the protocol
        parameters : dict
            necessary items:
                segmentation : int
                    the number of frames segmented
                intersect_d : float
                    Intersect distance in nanometers.
                roi_r : float
                    Radius of the local search region in nanometers.
                    Should be larger than the maximum expected drift
                    wihtin segmentation.
                dimensions : list of str
                    the dimensions undrifted, typically ['x', 'y'].
            optional items:
                progress : callback function
                    progress callback for status updates
        results : dict
            the results dict, created by the module_decorator

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results, updated with:
                success : bool
                    whether undrifting was successful
                fp_driftfile : str
                    filepath to drift txt file
                fp_fig : str
                    filepath to drift plot png
        """
        parameters_spec = {
            "segmentation": {
                "type": "int",
                "description": "the number of frames segmented",
                "unit": "frames",
                "min": 2,
                "max": 1000,
                "default": 50,
                "required": True,
            },
            "intersect_d": {
                "type": "float",
                "description": "Intersect distance in nanometers.",
                "unit": "nm",
                "min": 0,
                "required": True,
            },
            "roi_r": {
                "type": "float",
                "description": "Radius of the local search region in \
                nanometers. Should be larger than the maximum expected drift \
                wihtin segmentation.",
                "unit": "nm",
                "min": 0,
                "required": True,
            },
            "dimensions": {
                "type": "list",
                "description": "the dimensions undrifted, typically \
                    ['x', 'y'].",
                "element_type": "str",
                "default": ["x", "y"],
                "required": True,
            },
            # "progress": {
            #     "type": "function",
            #     "description": "progress callback for status updates",
            #     "required": False,
            # },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "success": {
                "type": "bool",
                "description": "whether undrifting was successful",
            },
            "fp_driftfile": {
                "type": "str",
                "description": "filepath to drift txt file",
            },
            "fp_fig": {
                "type": "str",
                "description": "filepath to drift plot png",
            },
        }

        return parameters_spec, results_spec

    def manual(self):
        """Handles a manual step: if the files required are not
        present, prompt the user to provide them. if they are, move
        to the next step.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                prompt : str
                    the user prompt
                filename : str
                    the file the user should provide.
            and optional keys:
                save_locs : bool
                    whether to save the locs into the results folder
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "prompt": {
                "type": "str",
                "description": "The user prompt",
                "required": True,
                "multiline": True,
            },
            "filename": {
                "type": "str",
                "description": "The file the user should provide",
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
        }

        return parameters_spec, results_spec

    def summarize_dataset(self):
        """Summarize dataset using various analysis methods

        Computes dataset quality metrics such as NeNa (Nearest Neighbor
        Analysis) and median localization precision.

        Parameters
        ----------
        i : int
            The index of the module in the workflow
        parameters : dict
            Required keys:
                methods : dict
                    Dictionary of analysis methods to run. Keys are
                    method names, values are method-specific parameter
                    dicts.
                    Supported methods:
                        "nena" : dict (no parameters)
                            Performs Nearest Neighbor Analysis to estimate
                            localization precision
                        "median-loc-precision" : dict
                            Calculates median localization precision
                            Optional keys:
                                qe_correction : float
                                    Quantum efficiency correction factor
                                    (default: 1)
        results : dict
            the results dict, created by the module_decorator

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results, updated with:
                nena : dict (if nena method used)
                    Dictionary with keys:
                        res : str - all best fit values
                        NeNa : str - formatted NeNa result
                        nena-px : float - NeNa value in pixels
                        nena-nm : float - NeNa value in nanometers
                        filepath_plot : str - path to NeNa plot
                median-loc-precision : dict (if median-loc-precision method
                        used)
                    Dictionary with keys:
                        median_lp-px : float - median localization
                            precision in pixels
                        median_lp-nm : float - median localization
                            precision in nanometers
        """
        parameters_spec = {
            "include_plots": {
                "type": "bool",
                "description": "Whether to include visualization plots",
                "default": True,
                "required": False,
            },
            "methods": {
                "type": "dict",
                "description": ("Methods to summarize"),
                "required": True,
                "properties": {
                    "nena": {
                        "type": "dict",
                        "description": "NeNa calculation",
                        "required": False,
                    },
                    "median-loc-precision": {
                        "type": "dict",
                        "description": "median localizatino precision \
                            calculation",
                        "required": False,
                        "properties": {
                            "qe_correction": {
                                "type": "float",
                                "description": "QE correction factor",
                                "default": 1,
                            },
                        },
                    },
                },
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "summary_report": {
                "type": "dict",
                "description": "Comprehensive analysis summary",
            },
            "nena, nena-nm": {
                "type": "float",
                "description": "NeNa value in nanometers",
            },
            "nena, nena-px": {
                "type": "float",
                "description": "NeNa value in pixels",
            },
            "nena, filepath_plot": {
                "type": "str",
                "description": "File path of the graph",
            },
            "median-loc-precision, median_lp-px": {
                "type": "float",
                "description": "Median localization precision in pixels",
            },
            "median-loc-precision, median_lp-nm": {
                "type": "float",
                "description": "Median localization precision in nanometers",
            },
        }

        return parameters_spec, results_spec

    def density(self):
        """Calculate local localization density

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                radius : float
                    the radius for calculating local density, in nm
            and optional keys:
                save_locs : bool
                    whether to save the locs into the results folder
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "radius": {
                "type": "float",
                "description": "Radius for local density calculation in nm",
                "unit": "nm",
                "min": 1.0,
                "max": 1000.0,
                "default": 50.0,
                "required": True,
            },
            # "save_locs": {
            #     "type": "bool",
            #     "description": (
            #         "Whether to save density-annotated localizations"
            #     ),
            #     "default": False,
            #     "required": False,
            # },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "nlocs": {
                "type": "int",
                "description": "Number of localizations processed",
                "min": 0,
            },
            "density_stats": {
                "type": "dict",
                "description": "Statistical summary of density calculations",
                "required": False,
            },
        }

        return parameters_spec, results_spec

    def dbscan(self):
        """Perform clustering using dbscan.

        Applies DBSCAN clustering algorithm to localizations, optionally
        replacing localizations with cluster centers for subsequent analysis.
        After this module, the standard locs will be the cluster centers.

        Parameters
        ----------
        i : int
            The index of the module in the workflow
        parameters : dict
            Required keys:
                radius : float
                    The DBSCAN radius parameter in nm (the xy search radius)
                min_samples : int
                    Minimum number of samples required for a cluster
                continue_with_centers : bool
                    Whether to replace localizations with cluster centers
            Optional keys:
                radius_z : float
                    Separate search radius in z (nm) for 3D data. Default
                    None = isotropic (``radius`` in every dimension). For
                    large datasets prefer smlm_clusterer / picasso_smlm_cluster
                    (dbscan wraps sklearn DBSCAN and does not scale).
                save_locs : bool
                    Whether to save clustered localization data to results
                    folder
        results : dict
            Automatic keys (provided by decorator):
                start time : str
                    Module execution start timestamp
                end time : str
                    Module execution end timestamp
                duration : float
                    Module execution duration in seconds
                folder : str
                    Output folder for module results
                folder : str
                    Output folder for generated files
            Results updated with:
                fp_fig_clustersizes : str
                    Filepath to cluster size distribution figure
                fp_centers : str
                    Filepath to cluster centers file

        Returns
        -------
        parameters : dict
            Input parameters (unchanged)
        results : dict
            Input results with clustering outputs and file paths
        """
        parameters_spec = {
            "radius": {
                "type": "float",
                "description": "The DBSCAN radius parameter in nm",
                "unit": "nm",
                "min": 1.0,
                "max": 1000.0,
                "default": 50.0,
                "required": True,
            },
            "min_samples": {
                "type": "int",
                "description": (
                    "Number of localizations within radius to consider a "
                    "given point a core sample."
                ),
                "min": 1,
                "max": 100,
                "default": 3,
                "required": True,
            },
            "min_locs": {
                "type": "int",
                "description": (
                    "Minimum number of localizations in a cluster. Clusters with"
                    "fewer localizations will be removed. Default is 0."
                ),
                "min": 0,
                "max": 100,
                "default": 0,
                "required": True,
            },
            "radius_z": {
                "type": "float",
                "description": (
                    "Separate search radius in z (nm) for 3D data. Empty = "
                    "isotropic (radius in every dimension). For large datasets "
                    "prefer smlm_clusterer / picasso_smlm_cluster."
                ),
                "unit": "nm",
                "min": 1.0,
                "max": 1000.0,
                "required": False,
            },
            "continue_with_centers": {
                "type": "bool",
                "description": (
                    "Whether to replace localizations with cluster centers"
                ),
                "default": True,
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for generated files",
            },
            "fp_fig_clustersizes": {
                "type": "str",
                "description": "Filepath to cluster size distribution figure",
            },
            "fp_centers": {
                "type": "str",
                "description": "Filepath to cluster centers file",
            },
        }

        return parameters_spec, results_spec

    def hdbscan(self):
        """Perform hdbscan clustering. After this module, the standard
        locs will be the cluster centers.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                min_cluster : float
                    the hdbscan min_cluster
                min_samples : float
                    the hdbscan min_sample
            and optional keys:
                save_locs : bool
                    whether to save the locs into the results folder
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "min_cluster": {
                "type": "int",
                "description": "Minimum cluster size for HDBSCAN",
                "min": 2,
                "max": 1000,
                "default": 5,
                "required": True,
            },
            "min_samples": {
                "type": "int",
                "description": "Minimum samples parameter for HDBSCAN",
                "min": 1,
                "max": 100,
                "default": 3,
                "required": True,
            },
            "continue_with_centers": {
                "type": "bool",
                "description": (
                    "Whether to use cluster centers for subsequent analysis"
                ),
                "default": True,
                "required": False,
            },
            # "save_locs": {
            #     "type": "bool",
            #     "description": "Whether to save clustered localization data",
            #     "default": False,
            #     "required": False,
            # },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "n_clusters": {
                "type": "int",
                "description": "Number of clusters identified",
                "min": 0,
                "required": False,
            },
            "cluster_centers": {
                "type": "numpy.ndarray",
                "description": "Coordinates of cluster centers",
                "required": False,
            },
        }

        return parameters_spec, results_spec

    def binding_event_analysis(self):
        """Evaluate binding events according to Philipp Steen's methods

        Steen, P.R., Unterauer, E.M., Masullo, L.A. et al.
        The DNA-PAINT palette: a comprehensive performance analysis
        of fluorescent dyes.
        Nat Methods (2024).
        https://doi.org/10.1038/s41592-024-02374-8

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                fp_locs : str
                    file path to the input (clustered) locs .hdf5

        Notes
        -----
        The acquisition's frame count and pixel size come from the dataset
        (``self.frames`` / ``self.pixelsize``), not from parameters. The
        former ``radius`` / ``min_binding_time`` form fields were removed: the
        analysis now lives in ``outpost.binding_events.Measurement``, which
        does not take them.
        """
        parameters_spec = {
            "fp_locs": {
                "type": "path",
                "description": "Filepath of the clustered .hdf5 locs to read",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "binding_events": {
                "type": "int",
                "description": "Number of binding events detected",
                "min": 0,
            },
        }

        return parameters_spec, results_spec

    def smlm_clusterer(self):
        """Perform smlm clustering. After this module, the standard
        locs will be the cluster centers.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                radius : float
                    the smlm radius, in nm
                min_locs : float
                    the smlm min_locs
            and optional keys:
                save_locs : bool
                    whether to save the locs into the results folder
                basic_fa : bool
                    the smlm basic fa, default: False
                radius_z : float
                    the smlm radius_z, default: None
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            # "method": {
            #     "type": "str",
            #     "description": "Clustering method to use",
            #     "options": ["voronoi", "dbscan_like", "hierarchical"],
            #     "required": True,
            # },
            "radius": {
                "type": "float",
                "description": "Clustering radius parameter [nm]",
                "unit": "nm",
                "min": 0.0,
                "max": 1000.0,
                "default": 50.0,
                "required": False,
            },
            "min_locs": {
                "type": "int",
                "description": "Minimum number of localizations in a cluster",
                "required": True,
            },
            "basic_fa": {
                "type": "bool",
                "description": "Whether to perform basic frame analysis",
                "default": False,
                "required": False,
            },
            "radius_z": {
                "type": "float",
                "description": "The smlm radius_z [nm]",
                "unit": "nm",
                "default": None,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "n_clusters": {
                "type": "int",
                "description": "Number of clusters found",
                "min": 0,
            },
        }

        return parameters_spec, results_spec

    def gaussian_mixture_cluster(self):
        """Perform clustering using gaussian mixture modelsAfter this module,
        the standard locs will be the Gaussian centers.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                locs : np.recarray
                    Localizations.
                info : list
                    Information dictionaries.
                min_locs : int
                    Minimum number of localizations per component. Used
                    to filter out components with too few localizations
                    that likely represent background.
            and optional keys:
                save_locs : bool
                    whether to save the locs into the results folder
                max_rounds_without_best_bic : int
                    (default=3)
                    Maximum number of rounds without BIC improvement to
                    terminate the optimal GMM search.
                bootstrap_check : bool (default=False)
                    If True, the standard error of the means (SEM) is
                    calculated using bootstrapping. If False, the
                    standard, single Gaussian SEM is used as
                    approximation.
                calibration : dict (default=None)
                    Calibration dictionary with x and y coefficients, z
                    step size and the number of frames. Only required for
                    3D data.
                asynch : bool (default=True)
                    If True, the GMM search is run in parallel using
                    multiprocessing. If False, the GMM search is run
                    without multiprocessing.
                callback_parent : function (default='silent')
                    Callback function's parent object for displaying
                    progress bar. If None, the progress bar displayed
                    directly to the console. If 'silent', no progress
                    is displayed
                sigma_bounds : float (not recommended)
                    Minimum standard deviation of the Gaussian components
                    in nanometers. Useful for avoiding overfitting within
                    a single localization cloud. Now using individual
                    loc precision, so min_sigma is not recommended.
                loc_prec_handle : Literal["local", "global", "abs"]
                    default: local
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "min_locs": {
                "type": "int",
                "description": "Minimum number of localizations in a \
                    component",
                "min": 0,
                "max": 50,
                "default": 3,
                "required": True,
            },
            "max_rounds_without_best_bic": {
                "type": "int",
                "description": "Maximum number of rounds without BIC \
                    improvement to\
                    terminate the optimal GMM search.",
                "default": 3,
                "required": False,
            },
            "bootstrap_check": {
                "type": "bool",
                "description": "If True, the standard error of the means \
                        (SEM) is calculated using bootstrapping. If False, \
                        the standard, single Gaussian SEM is used as\
                        approximation.",
                "default": False,
                "required": False,
            },
            "calibration": {
                "type": "dict",
                "description": "Astigmatism z-calibration (x/y coefficients, "
                "magnification). Only used in mode='astigmatism' to derive "
                "the axial precision when the locs lack lpz; not needed for "
                "spline fits, which provide lpz directly.",
                "default": None,
                "required": False,
            },
            "mode": {
                "type": "str",
                "description": "g5m z model. 'spline' reads lpz from the locs "
                "(spline 3D fit); 'astigmatism' derives it from calibration + "
                "sx/sy (Gaussian fit); 'auto' infers it from the recorded fit "
                "method.",
                "options": ["auto", "astigmatism", "spline"],
                "default": "auto",
                "required": False,
            },
            # "asynch": {
            #     "type": "bool",
            #     "description": "If True, the GMM search is run in parallel using\
            #             multiprocessing. If False, the GMM search is run\
            #             without multiprocessing.",
            #     "default": True,
            #     "required": False,
            # },
            # "sigma_bounds": {
            #     "type": "float",
            #     "description": "(not recommended)\
            #             Minimum standard deviation of the Gaussian components\
            #             in nanometers. Useful for avoiding overfitting within\
            #             a single localization cloud. Now using individual\
            #             loc precision, so min_sigma is not recommended.",
            #     "default": None,
            #     "required": False,
            # },
            "loc_prec_handle": {
                "type": "str",
                "description": 'One of ["local", "global", "abs"]',
                "default": "local",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "cluster_assignments": {
                "type": "numpy.ndarray",
                "description": "Cluster assignment probabilities",
            },
        }

        return parameters_spec, results_spec

    def nneighbor(self):
        """Perform nearest neighbor calculation. Plot NN histogram
        and radial distribution function.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                dims : list of str
                    the distance dimensions, e.g. ['x', 'y']
                    or ['x', 'y', 'z']
                nth_NN : int
                    calculate the 1st to nth nearest neighbor distances
                nth_rdf : int
                    calculate distances up to the 95th percile of the
                    nth_rdf nearest neighbor
                subsample_1stNN : int
                    by how much fold to subsample distances from the
                    median of the 1st nearest nteighbor. Default is 20
                add_column : bool
                    whether to add a column of nearest neighbor distance
                    to the locs
            and optional keys:
                save_locs : bool
                    whether to save the locs into the results folder
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "dims": {
                "type": "list",
                "description": "the distance dimensions, e.g. ['x', 'y']",
                "default": ["x", "y"],
                "required": True,
            },
            "nth_NN": {
                "type": "int",
                "description": "Number of nearest neighbors to calculate",
                "min": 1,
                "max": 50,
                "default": 5,
                "required": True,
            },
            "nth_rdf": {
                "type": "int",
                "description": "Calculate distances up to the 95th percile \
                    of the nth_rdf nearest neighbor",
                "min": 1,
                "required": True,
            },
            "subsample_1stNN": {
                "type": "float",
                "description": "By how much fold to subsample distances from \
                the median of the 1st nearest neighbor.",
                "min": 1,
                "default": 20,
                "required": False,
            },
            "add_column": {
                "type": "bool",
                "description": "Whether to add a column of nearest neighbor \
                    distance to the locs.",
                "default": False,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "nneighbor": {
                "type": "Path",
                "description": "File path to the nearest neighbor data",
            },
        }

        return parameters_spec, results_spec

    def fit_csr(self):
        """Fit a Completely Spatially Random Distribution to nearest neighbors.

        Fits CSR model to nearest neighbor distance distributions and evaluates
        goodness-of-fit using statistical measures and visualization.

        Parameters
        ----------
        i : int
            The index of the module in the workflow
        parameters : dict
            Required keys:
                dimensionality : int
                    Spatial dimensionality (2 or 3) for CSR model
            Optional keys:
                kmin : int
                    Lowest k-th nearest neighbor order to fit (default: 1)
                kmax : int
                    Highest neighbour order considered (default: 5)
                min_dist : float
                    Shortest neighbour distance in nm used in the fit
                    (maps to knn_density r_min)
                max_dist : float
                    Upper end in nm of the plotted distance histograms
                    (maps to knn_density r_max)
                n_simulations : int
                    Number of CSR simulations used for p-values and
                    goodness-of-fit (default: 99)
                gof_wasserstein_warn : float
                    Wasserstein goodness-of-fit warning threshold
                    (default: 0.3)
        results : dict
            Automatic keys (provided by decorator):
                start time : str
                    Module execution start timestamp
                end time : str
                    Module execution end timestamp
                duration : float
                    Module execution duration in seconds
                folder : str
                    Output folder for module results
                folder : str
                    Output folder for generated files
            Results updated with:
                density : float or list
                    Fitted spatial density value(s) in units^(-d)
                bkg_fraction : list
                    Background fraction values
                fp_fig : str or list
                    Filepath(s) to CSR fit visualization figure(s)
                wasserstein_distances_per_k : list
                    Wasserstein distances for each k-th nearest neighbor
                    order
                mean_wasserstein_distance : float or list
                    Mean Wasserstein distance across all k orders
                ks_pvalues_per_k : list
                    Kolmogorov-Smirnov p-values for each k-th NN order

        Returns
        -------
        parameters : dict
            Input parameters (unchanged)
        results : dict
            Input results with CSR fitting results and goodness-of-fit
            metrics
        """
        parameters_spec = {
            "dimensionality": {
                "type": "int",
                "description": "Spatial dimensionality (2 or 3) for CSR model",
                "options": [2, 3],
                "min": 2,
                "max": 3,
                "default": 2,
                "required": True,
            },
            "kmin": {
                "type": "int",
                "description": "Lowest k-th nearest neighbor order to fit",
                "min": 1,
                "max": 20,
                "default": 1,
                "required": False,
            },
            "kmax": {
                "type": "int",
                "description": "Highest neighbour order considered.",
                "min": 1,
                "max": 20,
                "default": 5,
                "required": False,
            },
            "min_dist": {
                "type": "float",
                "description": (
                    "Shortest neighbour distance in nm used in the fit"
                    + " (maps to knn_density r_min)"
                ),
                "unit": "nm",
                "min": 0.0,
                "max": 100.0,
                "required": False,
            },
            "max_dist": {
                "type": "float",
                "description": (
                    "Upper end in nm of the plotted distance histograms"
                    + " (maps to knn_density r_max)"
                ),
                "unit": "nm",
                "min": 10.0,
                "max": 10000.0,
                "required": False,
            },
            "n_simulations": {
                "type": "int",
                "description": (
                    "Number of CSR simulations used for p-values and"
                    + " goodness-of-fit."
                ),
                "min": 1,
                "default": 99,
                "required": False,
            },
            "gof_wasserstein_warn": {
                "type": "float",
                "description": "Wasserstein goodness-of-fit warning threshold.",
                "min": 0.0,
                "default": 0.3,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for generated files",
            },
            "density": {
                "type": ["float", "list"],
                "description": "Fitted spatial density value(s) in units^(-d)",
            },
            "bkg_fraction": {
                "type": "list",
                "description": "Background fraction values",
            },
            "fp_fig": {
                "type": ["str", "list"],
                "description": (
                    "Filepath(s) to CSR fit visualization figure(s)"
                ),
            },
            "wasserstein_distances_per_k": {
                "type": "list",
                "description": (
                    "Wasserstein distances for each k-th nearest neighbor"
                    + " order"
                ),
            },
            "mean_wasserstein_distance": {
                "type": ["float", "list"],
                "description": "Mean Wasserstein distance across all k orders",
            },
            "ks_pvalues_per_k": {
                "type": "list",
                "description": (
                    "Kolmogorov-Smirnov p-values for each k-th NN order"
                ),
            },
        }

        return parameters_spec, results_spec

    def save_single_dataset(self):
        """Saves the locs and info of a single dataset; makes loading
        for the aggregation workflow more straightforward.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                    filename : str
                        the name of the dataset
            and optional keys:
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "filename": {
                "type": "str",
                "description": (
                    "Custom filename for saved data. Defaults to the "
                    "dataset's tag from the tile parameters; the third "
                    "tuple element is the fallback for single-dataset "
                    "runs and tag-less aggregations (None = the "
                    "module's locs.hdf5 default)"
                ),
                "default": ("$$map", "#tags", None),
                "required": False,
            }
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "filepath": {
                "type": "str",
                "description": "Path to saved dataset file",
            },
        }

        return parameters_spec, results_spec

    # Aggregation workflow modules
    def load_datasets_to_aggregate(self):
        """Loads the results of single-dataset workflows

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                filepaths : list of str
                    the hdf5 files to load.
                tags : list of str
                    the tags to name the datasets
            and optional keys:
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "filepaths": {
                "type": "list",
                "description": "List of dataset files to load",
                "element_type": "file",
                "extensions": [".hdf5", ".h5"],
                "required": True,
            },
            "tags": {
                "type": "list",
                "description": "Custom tags for each dataset",
                "element_type": "str",
                # the module zips filepaths with tags, so this is
                # de-facto required
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "n_datasets": {
                "type": "int",
                "description": "Number of datasets loaded",
                "min": 0,
            },
        }

        return parameters_spec, results_spec

    def align_channels(self):
        """Aligns multiple channels to each other (part of an aggregation
        workflow)

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
            and optional keys:
                filepaths : list of str
                    the previously saved hdf5 files to be loaded and
                    aligned. if not given, the last processed data is used
                align_pars : dict
                    kwargs of outpost.alignment.channels.align_channels
                        max_iterations, convergence
                fp_fiducials : list of str
                    the previously saved hdf5 files of fiducial markers
                    to be loaded and aligned.
                fig_filename : str
                    the location to save the drift figure to
                crop_boundaries : bool
                    whether to crop the localizations according to the
                    image boundaries (after shifting)
                fp_co_shift_channel_locs : list of str
                    hdf5 files not in the 'main workflow' that should
                    be shifted as well. This could e.g. be clustered
                    localizations when the workflow has continued with
                    cluster centers
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            # "reference_channel": {
            #     "type": "int",
            #     "description": "Reference channel index for alignment",
            #     "min": 0,
            #     "max": 10,
            #     "default": 0,
            #     "required": False,
            # },
            "filepaths": {
                "type": "list",
                "description": "Filepaths to localization datasets to be \
                    aligned, in case the data from previous modules is not\
                    to be used.",
                "required": False,
            },
            "fp_fiducials": {
                "type": "list",
                "description": "Filepaths to localization datasets to be \
                    used as fiducial markers for alignment.",
                "required": False,
            },
            "align_pars": {
                "type": "dict",
                "description": "Parameters for alignment.",
                "properties": {
                    "max_iterations": {
                        "type": "int",
                        "description": "Maximum iterations of alogrithm.",
                        "default": 5,
                    },
                    "convergence": {
                        "type": "float",
                        "description": "Convergence criterion.",
                        "default": 0.001,
                    },
                    "force_method": {
                        "type": "str",
                        "description": "Whether to force a method or"
                        " let the alogritm decide on the best method."
                        "options: 'RCC', 'picked', 'RSSO'",
                        "default": None,
                    },
                    "max_shift": {
                        "type": "float",
                        "description": "Maximum allowed shift in alignment.",
                        "default": None,
                    },
                    "plot_histogram": {
                        "type": "bool",
                        "description": "Whether to plot the histogram.",
                        "default": False,
                    },
                    "plot_dir": {
                        "type": "str",
                        "description": "Which directory to plot into.",
                        "default": None,
                    },
                },
            },
            "fig_filename": {
                "type": "str",
                "description": "Filename of the figure to be generated.",
                "required": False,
            },
            "crop_boundaries": {
                "type": "bool",
                "description": "Whether to crop the data to the region of \
                    overlap of all channels.",
                "required": False,
            },
            "fp_co_shift_channel_locs": {
                "type": "list",
                "description": "Filepaths to locs that should be shifted along\
                    with the channel data, but not used for assessing \
                    alignment. This could e.g. be clustered locs, when the \
                    alignment is done based on cluster centers.",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "fp_fiducials": {
                "type": "list",
                "description": "Filepaths to the fiducials for all channels",
            },
            "shifts": {
                "type": "array",
                "description": "The shifts of channels relative to first.",
            },
            "alignment_matrix": {
                "type": "numpy.ndarray",
                "description": "Transformation matrix for alignment",
            },
        }

        return parameters_spec, results_spec

    def register_channels(self):
        """Register channels via bead-based transforms (aggregation workflow).

        Fits a higher-degree-of-freedom transform (affine / projective /
        polynomial) between channels from fiducial-bead movies and warps each
        channel's localizations into the reference channel frame. Complements
        the translation-only align_channels.

        Parameters
        ----------
        i : int
            the index of the module
        parameters : dict
            with required keys:
                bead_movies : list of str
                    one bead-calibration movie file per channel, in order
                box_size : int
                    box size used to detect and fit the beads
                min_gradient : float or list
                    minimum net gradient for a bead candidate
            and optional keys:
                model : str
                    transform model (affine / projective / polynomial2 /
                    polynomial3)
                reference : int
                    index of the reference channel
                filepaths : list of str
                    channel hdf5 files to load first
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "bead_movies": {
                "type": "list",
                "description": "One bead-calibration movie file per channel, \
                    in channel order.",
                "element_type": "str",
                "required": True,
            },
            "box_size": {
                "type": "int",
                "description": "Box size used to detect and fit the beads.",
                "min": 1,
                "max": 51,
                "default": 7,
                "required": True,
            },
            "min_gradient": {
                "type": "float",
                "description": "Minimum net gradient for a bead candidate \
                    (shared, or a per-channel list).",
                "min": 0.0,
                "required": True,
            },
            "model": {
                "type": "str",
                "description": "Transform model: 'affine' (default), \
                    'projective', 'polynomial2' or 'polynomial3'.",
                "default": "affine",
                "required": False,
            },
            "reference": {
                "type": "int",
                "description": "Index of the reference channel.",
                "min": 0,
                "max": 10,
                "default": 0,
                "required": False,
            },
            "filepaths": {
                "type": "list",
                "description": "Channel localization hdf5 files to load first \
                    (as in align_channels). If omitted, the channels already \
                    held are used.",
                "element_type": "str",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "registration_model": {
                "type": "str",
                "description": "The fitted transform model.",
            },
            "registration_rms": {
                "type": "list",
                "description": "Per-non-reference-channel registration RMS \
                    residual (px).",
            },
            "fp_calibration": {
                "type": "str",
                "description": "Filepath of the saved channel registration \
                    calibration.",
            },
        }

        return parameters_spec, results_spec

    def combine_channels(self):
        """Combines multiple channels into one dataset. This is relevant
        e.g. for RESI.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
            and optional keys:
                tag : str
                    the tag / name of the combined dataset
                combine_col : str
                    the column name for the IDs to the different datasets
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "channels": {
                "type": "list",
                "element_type": "str",
                "description": "Tags of the channels to combine (a subset). "
                "Only these are combined into 'tag'; the other channels are "
                "kept. Leave empty to combine all channels. Use several "
                "combine_channels modules for several RESI targets (e.g. the "
                "GFP rounds into 'GFP', the ALFA rounds into 'ALFA').",
                "required": False,
            },
            "channel_weights": {
                "type": "list",
                "description": "Relative weights for each channel",
                "element_type": "float",
                "min": 0.0,
                "max": 10.0,
                "required": False,
            },
            "tag": {
                "type": "str",
                "description": "The tag/name to assign to the combined \
                    dataset.",
                "required": False,
            },
            "combine_col": {
                "type": "str",
                "description": "The column name for the IDs to the different \
                    datasets. Allows back-tracking locs to their origin.",
                "default": "combine_id",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "combined_nlocs": {
                "type": "int",
                "description": (
                    "Total number of localizations in combined dataset"
                ),
                "min": 0,
            },
        }

        return parameters_spec, results_spec

    def save_datasets_aggregated(self):
        """Save data of multiple single-dataset workflows from one
        aggregation workflow.

        Saves all channel localization data and metadata from the aggregated
        workflow to individual files in the results folder.

        Parameters
        ----------
        i : int
            The index of the module in the workflow
        parameters : dict
            Required keys: (none)
            Optional keys: (none)
        results : dict
            The results dictionary, updated with:
                filepaths : list
                    List of all saved file paths from the aggregated
                    datasets

        Returns
        -------
        parameters : dict
            Input parameters (unchanged)
        results : dict
            Updated results dictionary with saved file paths
        """
        parameters_spec = {}

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "filepaths": {
                "type": "list",
                "description": (
                    "List of all saved file paths from the aggregated"
                    + " datasets"
                ),
                "element_type": "str",
            },
        }

        return parameters_spec, results_spec

    # def spinna_manual(self):
    #     """Direct implementation of spinna batch analysis.
    #     The current locs file(s) are saved into the results folder, and
    #     a template csv file is created. This csv needs to be filled out by the
    #     user in a manual step before the spinna analysis is carried out.

    #     Args:
    #         i : int
    #             the index of the module
    #         parameters: dict
    #             with required keys:
    #                 proposed_labeling_efficiency : float, range 0-100
    #                     labeling efficiency percentage, default for all targets
    #                     used proposed value in spinna_config.csv and can be
    #                     altered manually after the first run of this module
    #                 proposed_labeling_uncertainty : float
    #                     labeling uncertainty [nm]; good value is e.g. 5
    #                     used proposed value in spinna_config.csv and can be
    #                      alteredmanually after the first run of this module
    #                 proposed_n_simulate : int
    #                     number of target molecules to simulated;
    #                     good value is e.g. 50000
    #                     used proposed value in spinna_config.csv and can be
    #                     altered manually after the first run of this module
    #                 proposed_density : int
    #                     density to simulate;
    #                     area density if 2D; volume density if 3D
    #                     used proposed value in spinna_config.csv and can be
    #                     altered manually after the first run of this module
    #                 proposed_nn_plotted : int
    #                     number of nearest neighbors to plot
    #                     used proposed value in spinna_config.csv and can be
    #                      alteredmanually after the first run of this module
    #             and optional keys:
    #                 structures : list of dict
    #                     SPINNA structures. Each structure dict has
    #                         "Molecular targets": list of str,
    #                         "Structure title": str,
    #                         "TARGET_x": list of float,
    #                         "TARGET_y": list of float,
    #                         "TARGET_z": list of float,
    #                     where TARGET is one each of the target names in
    #                     "Molecular targets"
    #                 structures_d : float
    #                     distance between molecules within auto-generated
    #                     structures, in nm. Only necessary if 'structures'
    #                     is not given.
    #         results : dict
    #             the results this function generates. This is created
    #             in the decorator wrapper
    #     """
    #     parameters_spec = {
    #         "proposed_labeling_efficiency": {
    #             "type": "float",
    #             "description": "Labeling efficiency percentage, default for \
    #                 all targets used proposed value in spinna_config.csv and \
    #                 can be altered manually after the first run of this \
    #                 module",
    #             "min": 0.0,
    #             "max": 100.0,
    #             "required": True,
    #         },
    #         "proposed_labeling_uncertainty": {
    #             "type": "float",
    #             "description": "Labeling uncertainty [nm]; good value is e.g.\
    #                     5 used proposed value in spinna_config.csv and can be\
    #                     altered manually after the first run of this module",
    #             "default": 5,
    #             "required": True,
    #         },
    #         "proposed_n_simulate": {
    #             "type": "int",
    #             "description": "Number of Monte Carlo simulations",
    #             "min": 10,
    #             "max": 10000,
    #             "default": 1000,
    #             "required": True,
    #         },
    #         "proposed_density": {
    #             "type": "float",
    #             "description": "Density to simulate; area density if 2D; \
    #                 volume density if 3D used proposed value in \
    #                 spinna_config.csv and can be altered manually after the \
    #                 first run of this module",
    #             "required": True,
    #         },
    #         "proposed_nn_plotted": {
    #             "type": "int",
    #             "description": "Number of nearest neighbors to plot used \
    #                 proposed value in spinna_config.csv and can be \
    #                 alteredmanually after the first run of this module",
    #             "required": True,
    #         },
    #         "structures": {
    #             "type": "list",
    #             "element_type": "dict",
    #             "description": 'SPINNA structures. Each structure dict has \
    #                     "Molecular targets": list of str, \
    #                     "Structure title": str, \
    #                     "TARGET_x": list of float, \
    #                     "TARGET_y": list of float, \
    #                     "TARGET_z": list of float, \
    #                 where TARGET is one each of the target names in \
    #                 "Molecular targets"',
    #             "required": False,
    #         },
    #         "structures_d": {
    #             "type": "float",
    #             "description": "Distance between molecules within \
    #                 auto-generated structures, in nm. Only necessary if \
    #                 'structures' is not given.",
    #             "required": False,
    #         },
    #     }

    #     results_spec = {
    #         "start time": {
    #             "type": "str",
    #             "description": "Module execution start timestamp",
    #         },
    #         "end time": {
    #             "type": "str",
    #             "description": "Module execution end timestamp",
    #         },
    #         "duration": {
    #             "type": "float",
    #             "description": "Module execution duration in seconds",
    #             "min": 0.0,
    #         },
    #         "folder": {
    #             "type": "str",
    #             "description": "Output folder for module results",
    #         },
    #         "spinna_results": {
    #             "type": "dict",
    #             "description": "SPINNA analysis results",
    #         },
    #     }

    #     return parameters_spec, results_spec

    def spinna(self):
        """Direct implementation of spinna batch analysis.
        The current locs file(s) are saved into the results folder, and
        a template csv file is created. This csv needs to be filled out by the
        user in a manual step before the spinna analysis is carried out.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                labeling_efficiency : dict of float, range 0-1
                    labeling efficiency, for all targets
                labeling_uncertainty : float or dict of floats
                    labeling uncertainty [nm]; good value is e.g. 5
                    assumed the same value for all targets
                n_simulate : int
                    number of target molecules to simulated;
                    good value is e.g. 50000
                structures : str or list of dict
                    if str: filepath to a yaml file with the structures.
                    if list of dict:
                    SPINNA structures. Each structure dict has
                        "Molecular targets": list of str,
                        "Structure title": str,
                        "TARGET_x": list of float,
                        "TARGET_y": list of float,
                        "TARGET_z": list of float,
                    where TARGET is one each of the target names in
                    "Molecular targets"
                fp_mask_dict : str
                    the filepath to the mask_dict file
                density : list of float
                    density to simulate in 1/nm^d;
                    area density if 2D; volume density if 3D
                    (required: either density or density_app)
                random_rot_mode : '2D', or '3D'
                    Mode of molecule rotation in simulation
                sim_repeats : int
                    number of simulation repeats
                fit_NND_bin : float
                    bin size of fits
                fit_NND_maxdist : float
                    max of histogram
                n_nearest_neighbors : int
                    number of nearest neighbors to evaluate
                granularity : int
                the spinna granularity
            optional keys:
                density_app : list of float
                    apparent density in 1/nm^2;
                    this is the product of 'real' density & lbl efficiency
        """
        parameters_spec = {
            "labeling_efficiency": {
                "type": "dict",
                "element_type": "float",
                "description": "Labeling efficiency (0-1), for all targets",
                "min": 0.0,
                "max": 1.0,
                "required": True,
            },
            "labeling_uncertainty": {
                "type": "float",
                "description": (
                    "Fixed labeling uncertainty [nm], same value for all "
                    "targets (good value is e.g. 5). Used when "
                    "'labeling_uncertainty_screen' below is unchecked."
                ),
                "unit": "nm",
                "default": 5.0,
                "required": True,
            },
            "labeling_uncertainty_screen": {
                "type": "dict",
                "required": False,
                "description": (
                    "Screen a range of labeling uncertainties instead of "
                    "using the fixed value above; picasso fits the best "
                    "value per target (independent 1-D scans, so the cost "
                    "grows with the number of candidates)."
                ),
                "properties": {
                    "min": {
                        "type": "float",
                        "description": "Range start [nm]",
                        "unit": "nm",
                        "min": 0.0,
                        "default": 2.0,
                    },
                    "max": {
                        "type": "float",
                        "description": "Range end [nm] (inclusive)",
                        "unit": "nm",
                        "min": 0.0,
                        "default": 12.0,
                    },
                    "step": {
                        "type": "float",
                        "description": (
                            "Step [nm]; defines the number of candidates"
                        ),
                        "unit": "nm",
                        "min": 0.1,
                        "default": 2.0,
                    },
                },
            },
            "pair_distance_screen": {
                "type": "dict",
                "required": False,
                "description": (
                    "Screen a range of pair (heterodimer) distances via "
                    "picasso fit_le. Requires exactly two channel targets; "
                    "fits the best-fit separation between them AND the "
                    "labeling efficiency (so the 'labeling_efficiency' and "
                    "'structures' inputs are NOT used in this mode). "
                    "Combine with 'labeling_uncertainty_screen' to also "
                    "fit labeling uncertainty."
                ),
                "properties": {
                    "min": {
                        "type": "float",
                        "description": "Smallest separation [nm]",
                        "unit": "nm",
                        "min": 0.0,
                        "default": 5.0,
                    },
                    "max": {
                        "type": "float",
                        "description": "Largest separation [nm]",
                        "unit": "nm",
                        "min": 0.0,
                        "default": 40.0,
                    },
                    "step": {
                        "type": "float",
                        "description": (
                            "Step [nm]; defines the number of candidates"
                        ),
                        "unit": "nm",
                        "min": 0.1,
                        "default": 5.0,
                    },
                },
            },
            "n_simulate": {
                "type": "int",
                "description": "Number of target molecules to simulated.",
                "min": 10,
                "max": 10000,
                "default": 5000,
                "required": True,
            },
            "structures": {
                "type": "str",
                "description": "Filepath to yaml file with structure \
                    definition. Can also be a list of dict of the \
                    definitions.",
                "required": True,
            },
            "fp_mask_dict": {
                "type": "str",
                "description": "The filepath to the mask_dict file.",
                "required": True,
            },
            "density": {
                "type": "list",
                "element_type": "float",
                "description": "Densities to simulate in 1/nm^d; area density \
                    if 2D; volume density if 3D.",
                "required": True,
            },
            "sim_repeats": {
                "type": "int",
                "description": "Number of simulation repeats.",
                "required": True,
            },
            "fit_NND_bin": {
                "type": "float",
                "description": "bin size of fits",
                "required": True,
            },
            "fit_NND_maxdist": {
                "type": "float",
                "description": "Maximum of histogram shown",
                "required": True,
            },
            "n_nearest_neighbors": {
                "type": "int",
                "description": "Number of nearest neighbors to evaluate.",
                "required": True,
            },
            "granularity": {
                "type": "int",
                "description": "The spinna granularity",
                "required": True,
            },
            "random_rot_mode": {
                "type": "str",
                "description": "Mode of molecule rotation in the simulation.",
                "options": ["2D", "3D"],
                "default": "2D",
                "required": True,
            },
            "density_app": {
                "type": "float",
                "description": "Tpparent density in 1/nm^2; this is the \
                    product of 'real' density & lbl efficiency",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "spinna_results": {
                "type": "dict",
                "description": (
                    "SPINNA fit results, including fitted structure "
                    "proportions and, when screening, the best-fit "
                    "labeling uncertainty per target."
                ),
            },
            "best_labeling_uncertainty": {
                "type": "dict",
                "description": (
                    "Best-fit labeling uncertainty [nm] per target; only "
                    "present when labeling_uncertainty_screen (or "
                    "pair_distance_screen) is used."
                ),
            },
            "best_pair_distance": {
                "type": "float",
                "description": (
                    "Best-fit heterodimer separation [nm]; only present "
                    "when pair_distance_screen is used."
                ),
            },
            "fitted_labeling_efficiency": {
                "type": "dict",
                "description": (
                    "Labeling efficiency [%] fitted per target; only "
                    "present when pair_distance_screen is used."
                ),
            },
        }

        return parameters_spec, results_spec

    def spinna_batch(self):
        """Run a SPINNA batch analysis from a pre-existing config file.

        The current locs file(s) are saved as .hdf5 into the module's
        results folder. Their filepaths are written into the SPINNA
        batch config csv (given via ``fp_spinna_batch_config``) as one
        ``exp_data_<tag>`` column per channel, so the batch analysis
        runs on the locs produced by this workflow.

        File-path columns of the config csv (``structures_filename``,
        ``exp_data_*`` and ``mask_filename_*``) are converted to the
        current machine using the Drivepaths config. The modified
        config is written to a copy inside the module's results folder
        -- the user's original csv is not changed -- and that copy is
        passed on to picasso's batch analysis.

        The config csv must already be prepared by the user; only the
        ``exp_data_*`` columns are filled in here. See
        ``picasso.__main__._spinna_batch_analysis`` for the columns
        expected in the config file.

        Parameters
        ----------
        i : int
            the index of the module
        parameters : dict
            with required keys:
                fp_spinna_batch_config : str
                    path to the user-prepared spinna batch
                    analysis config csv file.
            with optional keys:
                use_workflow_locs : bool
                    whether to use the locs previously processed in
                    this workflow, otherwise those specified in the
                    csv. Default: False
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "fp_spinna_batch_config": {
                "type": "path",
                "description": "Path to the spinna batch analysis config file.",
                "required": True,
            },
            "use_workflow_locs": {
                "type": "bool",
                "description": "Use locs from workflow, otherwise as specified in csv.",
                "required": False,
                "default": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "fp_spinna_batch_config": {
                "type": "str",
                "description": "Path to the config csv copy actually used",
            },
            "result_dir": {
                "type": "str",
                "description": "Folder containing the SPINNA batch results",
            },
            "fp_summary": {
                "type": "str",
                "description": "Filepath of the SPINNA summary csv file",
            },
            "fp_figs": {
                "type": "list",
                "element_type": "str",
                "description": "Filepaths of the NND figures",
            },
        }

        return parameters_spec, results_spec

    def ripleysk2(self):
        """Perforn Ripley's K analysis between the channels using
        Rafal's code.

        Parameters
        ----------
        parameters:
            ripleys_n_random_controls : int
                number of random controls, default: 100
            ripleys_rmax : int
                the maximum radius, default 200
            ripleys_dr : float
                the radius interval, default 5
            radii : 1D np array
                the radius values. If given, ripleys_rmax and
                ripleys_dr are ignored.
            ripleys_threshold : float
                the threshold of ripleys integrals above which the
                interaction is deemed significant.
            area : float
                the cell area in µm^2
                optional. only used with controltype=CSR
            fp_mask : str
                the filepath to the cell mask.
                optional, only used with CSR. can be binary or density mask
            mask_pixel_size : float
                the pixel size of mask pixels (move to mask class which
                internally keeps this information)
                optional, only used with controltype=CSR
            metric : str
                the type of analysis: 'RK' for the standard
                Ripley's K analysis, or 'RDF' for calculation of the
                radial distribution function instead of K, and random
                controls by relocating each point by a random x/y in a
                circle with the currently investigated r, which preserves
                the density fluctuations (instead of CSR simulation)
                Alternatively, "FRC" for fraction of molecular types
                within the radii.
            controltype : str
                "CSR" or "RND". Control n_random_controls by either
                CSR simulation within the density mask, or randomizing
                the real data
            randomization_radius : float
                for controltype "RND", the radius [nm] by which
                to randomize.
                optional.
            shuffle_self : bool
                for metric "FRC", whether to shuffle only other types or
                also the self type
            relocate_self : bool
                for metric "FRC", whether to relocate centerpoints to
                'type_self' after shuffling.
            fraction_exclude
            significance_threshold : float
                threshold above which heatmap entries are colored
            normalization : str
            edge_correction : bool
                if True, only locs further from mask edges than max radius
                are used for evaluation
            showControlEnvelope : bool

        """
        parameters_spec = {
            "metric": {
                "type": "str",
                "description": "Analysis type: 'RK' (standard Ripley's K), "
                "'RDF' (radial distribution function) or 'FRC' (fraction "
                "of molecular types within the radii)",
                "options": ["RK", "RDF", "FRC"],
                "required": True,
            },
            "ripleys_n_random_controls": {
                "type": "int",
                "description": "Number of random controls",
                "default": 100,
                "required": False,
            },
            "ripleys_rmax": {
                "type": "int",
                "description": "The maximum radius (ignored if 'radii' "
                "is given)",
                "default": 200,
                "required": False,
            },
            "ripleys_dr": {
                "type": "float",
                "description": "The radius interval (ignored if 'radii' "
                "is given)",
                "default": 5,
                "required": False,
            },
            "radii": {
                "type": "list",
                "description": "The radius values in nm. If given, "
                "ripleys_rmax and ripleys_dr are ignored",
                "unit": "nm",
                "element_type": "float",
                "required": False,
            },
            "ripleys_threshold": {
                "type": "float",
                "description": "Threshold on the integrals above which an "
                "interaction is significant",
                "required": False,
            },
            "area": {
                "type": "float",
                "description": "Cell area in µm^2 (only with "
                "controltype='CSR')",
                "default": 1,
                "required": False,
            },
            "fp_mask": {
                "type": "path",
                "description": "Filepath to the cell mask (binary or "
                "density; only with CSR)",
                "required": False,
            },
            "controltype": {
                "type": "str",
                "description": "'CSR' (CSR simulation within the density "
                "mask) or 'RND' (randomize the real data)",
                "options": ["CSR", "RND"],
                "required": False,
            },
            "randomization_radius": {
                "type": "float",
                "description": "For controltype 'RND', the radius (nm) to "
                "randomize by",
                "unit": "nm",
                "required": False,
            },
            "shuffle_self": {
                "type": "bool",
                "description": "For metric 'FRC', whether to shuffle the "
                "self type too",
                "default": False,
                "required": False,
            },
            "relocate_self": {
                "type": "bool",
                "description": "For metric 'FRC', whether to relocate "
                "centerpoints to 'type_self' after shuffling",
                "default": False,
                "required": False,
            },
            "fraction_exclude_self": {
                "type": "bool",
                "description": "For metric 'FRC', types to exclude from "
                "the FRC fraction",
                "default": False,
                "required": False,
            },
            "normalize_to_bulkfraction": {
                "type": "bool",
                "description": "For metric 'FRC', whether to normalize to "
                "the bulk fraction",
                "required": False,
            },
            "significance_threshold": {
                "type": "float",
                "description": "Threshold above which heatmap entries "
                "are colored",
                "required": False,
            },
            "normalization": {
                "type": "str",
                "description": "The normalization to apply",
                "required": False,
            },
            "aggfun": {
                "type": "str",
                "description": "Aggregation function for the controls",
                "required": False,
            },
            "edge_correction": {
                "type": "bool",
                "description": "If True, only locs further from the mask "
                "edges than the max radius are used",
                "required": False,
            },
            "showControlEnvelope": {
                "type": "bool",
                "description": "Whether to show the control envelope in "
                "plots",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "ripley_k2_values": {
                "type": "numpy.ndarray",
                "description": "Calculated Ripley's K values (variant 2)",
            },
        }

        return parameters_spec, results_spec

    def ripleysk_average2(self):
        """Average the results of multiple Ripley's K Analyses, analyse
        the significant pairs after averaging, and save them into the
        separate workflow manual folders (for further analysis there)

        Parameters
        ----------
        parameters:
            # fp_ripleys_integrals : list of str
            #     the various single analyses to average, e.g. of
            #     different workflows
            fp_workflows : list of str
                the paths to the folders of separate workflows
                where the separate ripleys analyses have been done
            report_names : list of str
                the report names of those worklfows
            ripleys_threshold : float
                the threshold of ripleys integrals above which the
                interaction is deemed significant.
            metric : str
                the type of analysis: 'RK' for the standard
                Ripley's K analysis, or 'RDF' for calculation of the
                radial distribution function instead of K, and random
                controls by relocating each point by a random x/y in a
                circle with the currently investigated r, which preserves
                the density fluctuations (instead of CSR simulation)
            controltype : str
                "CSR" or "RND". Control n_random_controls by either
                CSR simulation within the density mask, or randomizing
                the real data
            randomization_radius : float
                for controltype "RND", the radius [nm] by which to
                randomize.
            # output_folders : list of str
            #     folders to write the significant pairs into. This can
            #     e.g. be the 'manual' results folders of the
            #     workflows, so these can proceed.
        optional:
            swkfl_ripleysk_key : str
                the results key of the ripleysk2 module.
                e.g. '05_ripleysk2'
            swkfl_manual_key : str
                the results key of the manual module to save the
                integrals to
            if those two are not given, saving is not performed
        """
        parameters_spec = {
            "fp_workflows": {
                "type": "list",
                "description": "Paths to the folders of the separate "
                "workflows where the individual Ripley's analyses were done",
                "element_type": "str",
                "required": True,
            },
            "report_names": {
                "type": "list",
                "description": "The report names of those workflows",
                "element_type": "str",
                "required": True,
            },
            "swkfl_ripleysk_key": {
                "type": "str",
                "description": "The results key of the ripleysk2 module, "
                "e.g. '05_ripleysk2'",
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "alternative_average_k": {
                "type": "numpy.ndarray",
                "description": "Alternative averaged Ripley's K values",
            },
        }

        return parameters_spec, results_spec

    def protein_interactions(self):
        """Perform interaction analysis on those dataset pairs that showed
        significance in Ripley's K analysis. The interaction analysis consists
        of
        (1) calculating proportion of singly or doubly co-occurring instances
            of the single receptors (in clusters)
        (2) calculating the co-occurrence of these single or double events of
            one receptor with single or double events of another receptor
            within a cluster (where Ripley's K showed significance)
        This approach stems from a time of early development of SPINNA.
        Nowadays, this could be done directly but potentially with slightly
        different results.
        Fixed to 2D. Fixed to only using 1st nearest neighbor

        Parameters
        ----------
        parameters:
            channel_map : dict
                maps between channels (protein names, tags before
                combining) and index in the combine_id column of combined
                locs
            labeling_efficiency : dict, channel tag to float, range 0-100
                labeling efficiency percentage, default for all targets
            labeling_uncertainty : dict, channel tag to float
                labeling uncertainty [nm]; good value is e.g. 5
            n_simulate : int
                number of target molecules to be simulated;
                good value is e.g. 50000
            density : dict, channel tag to float
                density to simulate [nm^2 or nm^3];
                area density if 2D; volume density if 3D
            nn_nth : int
                number of nearest neighbors to analyse
            structure_distance : float
                the protein distance between each other in nm
            res_factor : float
                the spinna res_factor
            sim_repeats : int
                number of simulation repeats, for noise reduction
            interaction_pairs: list of list of two strings, or str
                pairs that are able to interact
                if str: filepath to a yaml file with list of tuples
        """
        parameters_spec = {
            "channel_map": {
                "type": "dict",
                "description": "Maps between channels (protein names, tags "
                "before combining) and index in the combine_id column of "
                "combined locs",
                "required": True,
            },
            "labeling_efficiency": {
                "type": "dict",
                "description": "Labeling efficiency per channel tag "
                "(range 0-100)",
                "required": True,
            },
            "labeling_uncertainty": {
                "type": "dict",
                "description": "Labeling uncertainty [nm] per channel tag "
                "(good value e.g. 5)",
                "required": True,
            },
            "n_simulate": {
                "type": "int",
                "description": "Number of target molecules to simulate "
                "(good value e.g. 50000)",
                "required": True,
            },
            "density": {
                "type": "dict",
                "description": "Density to simulate per channel tag "
                "[nm^2 or nm^3]; area density if 2D, volume density if 3D",
                "required": True,
            },
            "nn_nth": {
                "type": "int",
                "description": "Number of nearest neighbors to analyse",
                "required": True,
            },
            "structure_distance": {
                "type": "float",
                "description": "The protein distance between each other in nm",
                "unit": "nm",
                "required": True,
            },
            "res_factor": {
                "type": "float",
                "description": "The spinna res_factor",
                "required": True,
            },
            "sim_repeats": {
                "type": "int",
                "description": "Number of simulation repeats, for noise "
                "reduction",
                "required": True,
            },
            "interaction_pairs": {
                "type": "list",
                "description": "Pairs that are able to interact (list of "
                "two-string lists, or a filepath to a yaml of tuples)",
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "interaction_map": {
                "type": "numpy.ndarray",
                "description": "Spatial interaction map",
            },
        }

        return parameters_spec, results_spec

    def protein_interactions_average(self):
        """Average the results of multiple "protein_interactions" analyses.
        Create a bar plot with mean and stddev of the different proportions
        of interaction partners.

        Parameters
        ----------
        parameters:
            fp_workflows : list of str
                the paths to the folders of separate workflows
                where the separate ripleys analyses have been done
            report_names : list of str
                the report names of those worklfows
            swkfl_protint_key : str
                the results key of the protein interactions module.
                e.g. '05_protein_interactions'
        optional:
        """
        parameters_spec = {
            "normalization_method": {
                "type": "str",
                "description": "Method for normalizing interactions",
                "options": ["by_area", "by_density", "none"],
                "default": "by_area",
                "required": False,
            },
            "fp_workflows": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: the paths to the folders of separate workflows where the separate ripleys analyses have been done
                # Hint: type appears to be list
            },
            "report_names": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: the report names of those worklfows
                # Hint: type appears to be list
            },
            "swkfl_protint_key": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: the results key of the protein interactions module. e.g. '05_protein_interactions' optional:
                # Hint: type appears to be str
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "average_interactions": {
                "type": "dict",
                "description": "Averaged interaction statistics",
            },
        }

        return parameters_spec, results_spec

    def create_mask(self):
        """
        This is Susanne's implementation of calculating a cell mask,
        written (ni part?) for the initial version of the DC-Atlas.
        May be obsolete with create_mask2, but kept for backwards
        compatibility. To be deprecated on the long run.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                fp_channel_map : str
                    filepath to the map from 'combine_channels' module,
                    which is a dict from channel name to ID int in the
                    locs['combine_id']
                fp_combined_locs : str
                    filepath to the locs combined in 'combine_channels'
                    module
                margin : float
                    Size of the added empty margin to the FOV, in nm
                binsize : float
                    Size o fthe 2D histogram bins of the first step, in nm
                sigma_mask_blur : int
                    parameter of the gaussian blur in binsize units
                mask_resolution : float
                    Controls the digital resolution of the mask, in nm
                combine_col : str
                    the name of the combine column, e.g. 'combine_id'
                    or 'protein'. Same as used in 'combine_channels' module
            and optional keys:
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "fp_channel_map": {
                "type": "path",
                "description": "Filepath to the map from 'combine_channels' "
                "module (dict from channel name to ID int in "
                "locs['combine_id'])",
                "required": True,
            },
            "fp_combined_locs": {
                "type": "path",
                "description": "Filepath to the locs combined in the "
                "'combine_channels' module",
                "required": True,
            },
            "margin": {
                "type": "float",
                "description": "Size of the empty margin added to the FOV, "
                "in nm",
                "unit": "nm",
                "required": True,
            },
            "binsize": {
                "type": "float",
                "description": "Size of the first-step 2D histogram bins, "
                "in nm",
                "unit": "nm",
                "required": True,
            },
            "sigma_mask_blur": {
                "type": "int",
                "description": "Gaussian-blur parameter, in binsize units",
                "required": True,
            },
            "mask_resolution": {
                "type": "float",
                "description": "Digital resolution of the mask, in nm",
                "unit": "nm",
                "required": True,
            },
            "combine_col": {
                "type": "str",
                "description": "Name of the combine column (e.g. "
                "'combine_id' or 'protein')",
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "mask": {
                "type": "numpy.ndarray",
                "description": "Generated density mask",
            },
        }

        return parameters_spec, results_spec

    def create_mask2(self):
        """
        This is Rafal's implementation of cell masking, written for the
        3rd version of the DC Atlas. It is (mostly?) identical with an
        implementation of it in spinna, which will be integrated into
        picasso soon. Evaluate deprecation (or moving source from
        outpost/spatial_stats/ripleys to picasso/spinna) at that time.

        the locs must be protein positions at this stage.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                binsize : float
                    the bin size in nanometers. A good value is 20
                blursize : float
                    the gaussian blur to apply in nanometers.
                    A good value is 400
                mask_pixel_size : float
                    the pixelsize of the final mask, in nanometers.
                    Often used: 10
                threshold : float
                    the threshold value below which the mask is set
                    to zero. For example 1 / 3
                binary : boolean
                    whether to create a binary or density mask
                select_cell : boolean
                    whether to select the largest connected component,
                    assumed to be the cell of interest.
                fill_holes : boolean
                    whether to fill holes in the cell mask
                dilate_nm : float
                    the nanometers to dilate the mask (useful if a large
                    threshold has been used)
                apply_to_locs : boolean
                    whether to drop all localizations outside the area
            and optional keys:
                fp_combined_locs : str default: None or ''
                    filepath to the locs combined in 'combine_channels'
                    module. If None or '', loaded channel_locs is used
                fp_channel_map : str
                    filepath to the map from 'combine_channels' module,
                    which is a dict from channel name to ID int in the
                    locs['combine_id']
                combine_col : str
                    the name of the combine column, e.g. 'combine_id'
                    or 'protein'. Same as used in 'combine_channels' module
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "binsize": {
                "type": "float",
                "description": "The bin size in nanometers.",
                "unit": "nm",
                "default": 20,
                "min": 0,
                "required": True,
            },
            "blursize": {
                "type": "float",
                "description": "The gaussian blur to apply in nanometers.",
                "unit": "nm",
                "min": 0,
                "default": 400,
                "required": True,
            },
            "mask_pixel_size": {
                "type": "float",
                "description": "The pixelsize of the final mask, in \
                    nanometers.",
                "unit": "nm",
                "min": 0,
                "required": True,
            },
            "threshold": {
                "type": "float",
                "description": "The threshold value below which the mask \
                    is set to zero.",
                "min": 0,
                "default": 0.333,
                "required": True,
            },
            "binary": {
                "type": "bool",
                "description": "Whether to create a binary or density mask",
                "required": True,
            },
            "select_cell": {
                "type": "bool",
                "description": "Whether to select the nth largest connected \
                    component, assumed to be the cell of interest.",
                "required": True,
            },
            "nth_largest_cell": {
                "type": "int",
                "description": "If select_cell is True: Select the nth \
                    largest cell by area (1 = largest, 2 = second \
                    largest, ...).",
                "default": 1,
                "min": 1,
                "required": True,
            },
            "skip_if_missing_cell": {
                "type": "bool",
                "description": "If select_cell + nth_largest_cell: when the \
                    requested cell does not exist (fewer cells than \
                    nth_largest_cell), skip this branch instead of reusing the \
                    smallest cell. Use inside a branch that over-requests \
                    cells.",
                "default": False,
                "required": False,
            },
            "fill_holes": {
                "type": "bool",
                "description": "Whether to fill holes in the cell mask",
                "required": True,
            },
            "dilate_nm": {
                "type": "float",
                "description": "The nanometers to dilate the mask (useful \
                    if a large threshold has been used)",
                "unit": "nm",
                "required": True,
            },
            "apply_to_locs": {
                "type": "bool",
                "description": "Whether to drop all localizations outside \
                    the masked area.",
                "required": True,
            },
            "fp_combined_locs": {
                "type": "path",
                "description": "Filepath to the locs combined previously \
                    in 'combine_channels' module. If None or '', \
                    loaded channel_locs is used",
                "required": False,
            },
            "fp_channel_map": {
                "type": "path",
                "description": "Filepath to the map from 'combine_channels' \
                    module, which is a dict from channel name to ID int in \
                    the locs['combine_id']",
                "required": False,
            },
            "combine_col": {
                "type": "str",
                "description": "The name of the combine column, e.g. \
                    'combine_id' or 'protein'. Same as used in \
                    'combine_channels' module",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "fp_mask": {
                "type": "Path",
                "description": "Path to the saved mask",
            },
            "area": {
                "type": "float",
                "description": "area in µm^2",
            },
        }

        return parameters_spec, results_spec

    def refine_mask_by_density(self):
        """
        This module analyses and refines a previously created mask for
        even signal.
        Particularly, the density histogram of the mask bins are plotted,
        and an area of homogeneous density can be selected

        The locs must be protein positions at this stage.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                fp_mask : str
                    the file path to the mask
                min_density, max_density : float
                    the density range to select
            and optional keys:
                nbins : int
                    the number of bins for plotting
                nth_largest : int
                    select the nth largest area in density range.
                    1-based: set 1 for largest.
                apply_to_locs : bool
                    whether to apply the created mask to the locs
                smoothe_nm : float
                    the number of nanometers to dilate and erode
                    the mask. This can be useful to remove excessive
                    holes and ragging in the mask due to the
                    density thresholding
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            # "density_range": {
            #     "type": "tuple",
            #     "description": "Min and max density values",
            #     "length": 2,
            #     "element_type": "float",
            #     "required": True,
            # },
            # "refinement_method": {
            #     "type": "str",
            #     "description": "Method for mask refinement",
            #     "options": ["erosion", "dilation", "opening", "closing"],
            #     "default": "opening",
            #     "required": False,
            # },
            "fp_mask": {
                "type": "path",
                "description": "The file path to the mask to refine.",
                "required": True,
            },
            "density_std_cutoff": {
                "type": "float",
                "description": "Density range in units of std/median, "
                "symmetric around median. Alternative to max/min",
                "min": 0,
                "default": 0,
                "required": False,
            },
            "min_density": {
                "type": "float",
                "description": "Lower density cutoff in µm^(-2). "
                "Alternative to density_std_cutoff",
                "default": 0,
                "min": 0,
                "required": False,
            },
            "max_density": {
                "type": "float",
                "description": "Higher density cutoff in µm^(-2). "
                "Alternative to density_std_cutoff",
                "default": 0,
                "min": 0,
                "required": False,
            },
            "nbins": {
                "type": "int",
                "description": "The number of bins for plotting",
                "required": False,
            },
            "nth_largest": {
                "type": "int",
                "description": "Select the nth largest contiguous area in density "
                "range (1 = largest, 2 = second largest, ...).",
                "required": False,
                "min": 1,
                "default": 1,
            },
            "apply_to_locs": {
                "type": "bool",
                "description": "Whether to apply the created mask to the \
                    locs.",
                "required": False,
            },
            "smoothe_nm": {
                "type": "float",
                "description": "The distance in nanometers to dilate and erode\
                    the mask. This can be useful to remove excessive holes and\
                    ragging in the mask due to the density thre...",
                "unit": "nm",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "refined_mask": {
                "type": "numpy.ndarray",
                "description": "Refined density mask",
            },
        }

        return parameters_spec, results_spec

    def dbscan_molint(self):
        """TO BE CLEANED UP
        dbscan implementation for molecular interactions workflow

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                fp_channel_map : str
                    filepath to the map from 'combine_channels' module,
                    which is a dict from channel name to ID int in the
                    locs['combine_id']
                epsilon_nm : float
                    dbscan epsilon in nm
                minpts : int
                    minimum number of points
                sigma_linker : float
                    ... in nm
                fp_merge_mask : str
                    filepath to the merge mask (generated in module
                    'create_mask')
                thresh_type : str
                    ...
                cell_name : str
                    the name of the cell currently analyzed
            and optional keys:
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "fp_channel_map": {
                "type": "path",
                "description": "Filepath to the map from 'combine_channels' "
                "module (dict from channel name to ID int in "
                "locs['combine_id'])",
                "required": True,
            },
            "epsilon_nm": {
                "type": "float",
                "description": "DBSCAN epsilon in nm",
                "unit": "nm",
                "required": True,
            },
            "minpts": {
                "type": "int",
                "description": "Minimum number of points",
                "required": True,
            },
            "sigma_linker": {
                "type": "float",
                "description": "Linker size in nm",
                "unit": "nm",
                "required": True,
            },
            "fp_merge_mask": {
                "type": "path",
                "description": "Filepath to the merge mask (generated in "
                "module 'create_mask')",
                "required": True,
            },
            "thresh_type": {
                "type": "str",
                "description": "Threshold type",
                "required": True,
            },
            "cell_name": {
                "type": "str",
                "description": "The name of the cell currently analyzed",
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "interaction_clusters": {
                "type": "numpy.ndarray",
                "description": "Clustered interaction data",
            },
        }

        return parameters_spec, results_spec

    def CSR_sim_in_mask(self):
        """TO BE CLEANED UP
        simulate CSR within a density mask, and perform dbscan as well

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                fp_channel_map : str
                    filepath to the map from 'combine_channels' module,
                    which is a dict from channel name to ID int in the
                    locs['combine_id']
                fp_mask_dict : str
                    filepath to the mask_dict.pkl file generated in
                    the 'create_mask' module
                N_repeats : int
                    number of simulation repeats
                epsilon_nm : float
                    dbscan epsilon in nm
                minpts : int
                    minimum number of points
                sigma_linker : float
                    ... in nm
                fp_merge_mask : str
                    filepath to the merge mask (generated in module
                    'create_mask')
            and optional keys:
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "n_simulations": {
                "type": "int",
                "description": "Number of CSR simulations",
                "min": 10,
                "max": 10000,
                "default": 1000,
                "required": True,
            },
            "seed": {
                "type": "int",
                "description": "Random seed for reproducibility",
                "min": 0,
                "max": 2**32 - 1,
                "required": False,
            },
            "fp_channel_map": {
                "type": "path",
                "description": "Filepath to the map from \
                    'combine_channels' module, which is a dict from \
                    channel name to ID int in the locs['combine_id']",
                "required": True,
            },
            "fp_mask_dict": {
                "type": "path",
                "description": "Filepath to the mask_dict.pkl file \
                    generated in the 'create_mask' module",
                "required": True,
            },
            "N_repeats": {
                "type": "int",
                "description": "Number of simulation repeats",
                "required": True,
            },
            "epsilon_nm": {
                "type": "float",
                "description": "dbscan epsilon in nm",
                "unit": "nm",
                "required": True,
            },
            "minpts": {
                "type": "int",
                "description": "minimum number of points",
                "required": True,
            },
            "sigma_linker": {
                "type": "float",
                "description": "... in nm",
                "unit": "nm",
                "required": True,
            },
            "fp_merge_mask": {
                "type": "str",
                "description": "Filepath to the merge mask \
                    (generated in module)",
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "csr_simulations": {
                "type": "list",
                "description": "Generated CSR simulation data",
                "element_type": "numpy.ndarray",
            },
        }

        return parameters_spec, results_spec

    def find_cluster_motifs(self):
        """Analyses the binary barcode results of _do_dbscan_molint.
        Compares experimental to CSR data.
        Merged for multiple cells

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                fp_workflows : list of str
                    the paths to the folders of separate workflows
                    where the separate ripleys analyses have been done
                report_names : list of str
                    the report names of those worklfows
                swkfl_dbscan_molint_key : str
                    the results key of the dbscan module.
                    e.g. '09_dbscan_molint'
                swkfl_CSR_sim_in_mask_key : str
                    the results key of the CSR dbscan module.
                    e.g. '10_CSR_sim_in_mask'
                population_threshold : float, 0 - 1
                    only select barcodes with a relative population
                    larger than this
                ttest_pvalue_max : float, < 0
                    the pvalue below which the difference between number
                    of clusters found for a barcode between exp and csr
                    is deemed significant
                channel_colors : list of str
                    colors to describe the receptors with
            and optional keys:
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "fp_workflows": {
                "type": "list",
                "description": "Paths to the folders of the separate "
                "workflows to merge",
                "element_type": "str",
                "required": True,
            },
            "report_names": {
                "type": "list",
                "description": "The report names of those workflows",
                "element_type": "str",
                "required": True,
            },
            "swkfl_dbscan_molint_key": {
                "type": "str",
                "description": "The results key of the DBSCAN module, "
                "e.g. '09_dbscan_molint'",
                "required": True,
            },
            "swkfl_CSR_sim_in_mask_key": {
                "type": "str",
                "description": "The results key of the CSR DBSCAN module, "
                "e.g. '10_CSR_sim_in_mask'",
                "required": True,
            },
            "population_threshold": {
                "type": "float",
                "description": "Only select barcodes with a relative "
                "population above this (0 - 1)",
                "min": 0.0,
                "max": 1.0,
                "required": True,
            },
            "ttest_pvalue_max": {
                "type": "float",
                "description": "The p-value below which the exp-vs-CSR "
                "difference in cluster count for a barcode is significant",
                "min": 0.0,
                "max": 1.0,
                "required": True,
            },
            "cellfraction_threshold": {
                "type": "float",
                "description": "The fraction of cells (0 - 1) that must "
                "carry the barcode at least once",
                "min": 0.0,
                "max": 1.0,
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "identified_motifs": {
                "type": "list",
                "description": "List of identified cluster motifs",
                "element_type": "dict",
            },
        }

        return parameters_spec, results_spec

    def interaction_graph(self):
        """Plot the interaction graph, displaying the different targets
        and their interactions in a graph. The node sizes denote the
        density, and the ripley interaction matrix is represented in the
        edges.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                fp_workflows : list of str
                    the paths to the folders of separate workflows
                    where the separate ripleys analyses have been done
                report_names : list of str
                    the report names of those worklfows
                swkfl_protint_key : str
                    the results key of the protein_interactions module.
                    e.g. '09_protein_interactions'
                fp_density : str
                    fp to the denfsities of the channels.
                fp_ripleys_meanvals : str
                    the filepath to the interaction matrix
                edge_factor : float
                    factor to display useful sizes
                node_factor : float
                    factor to display useful sizes
                channel_colors : list of str
                    colors to describe the receptors with
            and optional keys:
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "fp_workflows": {
                "type": "list",
                "description": "Paths to the folders of the separate "
                "workflows where the separate ripleys analyses were done",
                "element_type": "str",
                "required": True,
            },
            "report_names": {
                "type": "list",
                "description": "The report names of those workflows",
                "element_type": "str",
                "required": True,
            },
            "swkfl_protint_key": {
                "type": "str",
                "description": "The results key of the protein_interactions "
                "module, e.g. '09_protein_interactions'",
                "required": True,
            },
            "fp_ripleys_meanvals": {
                "type": "path",
                "description": "The filepath to the interaction matrix",
                "required": True,
            },
            "node_factor": {
                "type": "float",
                "description": "Factor to display useful node sizes",
                "required": True,
            },
            "edge_factor": {
                "type": "float",
                "description": "Factor to display useful edge sizes",
                "required": True,
            },
            "channel_colors": {
                "type": "list",
                "description": "Colors to describe the receptors with",
                "element_type": "str",
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "interaction_graph": {
                "type": "dict",
                "description": "Generated interaction graph data",
            },
        }

        return parameters_spec, results_spec

    def plot_densities(self):
        """Aggregate densities and cell areas of multiple datasets and
        plot them

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                fp_workflows : list of str
                    the paths to the folders of separate workflows
                    where the separate ripleys analyses have been done
                report_names : list of str
                    the report names of those worklfows
                swkfl_create_mask_key : str
                    the results key of the dbscan module.
                    e.g. '11_create_mask'
                swkfl_protint_key : str
                    the results key of the protein_interactions module.
                    e.g. '09_protein_interactions'
            and optional keys:
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "plot_type": {
                "type": "str",
                "description": "Type of density plot",
                "options": ["heatmap", "contour", "3d"],
                "default": "heatmap",
                "required": False,
            },
            "color_map": {
                "type": "str",
                "description": "Color map for visualization",
                "options": ["viridis", "plasma", "hot", "jet"],
                "default": "viridis",
                "required": False,
            },
            "fp_workflows": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: the paths to the folders of separate workflows where the separate ripleys analyses have been done
                # Hint: type appears to be list
                # Hint: required = True
            },
            "report_names": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: the report names of those worklfows
                # Hint: type appears to be list
                # Hint: required = True
            },
            "swkfl_create_mask_key": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: the results key of the dbscan module. e.g. '11_create_mask'
                # Hint: type appears to be str
                # Hint: required = True
            },
            "swkfl_protint_key": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: the results key of the protein_interactions module. e.g. '09_protein_interactions'
                # Hint: type appears to be str
                # Hint: required = True
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "density_plots": {
                "type": "list",
                "description": "Generated density plot file paths",
                "element_type": "str",
            },
        }

        return parameters_spec, results_spec

    def find_gold(self):
        """Find localizations stemming from gold beads based on blinking
        kinetics.
        The metrics used are number of locs and rms deviation from mean
        frame

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
            and optional keys:
                remove_gold : bool
                    if present and set to True, the gold locs
                    are discarded and self.locs is set to the
                    nongold-locs
                diameter : float
                    the pick similar diameter for identifying gold
                std_range, mean_rmsd : float
                    the pick similar parameters identifying gold
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "remove_gold": {
                "type": "bool",
                "description": "If present and set to True, the gold \
                    locs are discarded and self.locs is set to the \
                    nongold-locs",
                "required": False,
            },
            "diameter": {
                "type": "float",
                "description": "The pick-similar diameter for identifying "
                "gold",
                "min": 0.0,
                "default": 2.5,
                "required": False,
            },
            "std_range": {
                "type": "float",
                "description": "The pick-similar std_range parameter "
                "identifying gold (picasso.pick_gold default 1.4)",
                "min": 0.0,
                "default": 1.4,
                "required": False,
            },
            "mean_rmsd": {
                "type": "float",
                "description": "The pick-similar mean_rmsd (nm) identifying "
                "gold (picasso.pick_gold default 50.0)",
                "min": 0.0,
                "default": 50.0,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "gold_locs": {
                "type": "numpy.ndarray",
                "description": "Identified gold bead localizations",
            },
            "fp_gold": {
                "type": "str",
                "description": "filepath to the gold locs found",
            },
            "fp_nogold": {
                "type": "str",
                "description": "Filepath to the non-gold locs",
            },
        }

        return parameters_spec, results_spec

    def find_similar(self):
        """pick similar in nlocs/rmsd space (with specified limits in
        that space).

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                diameter : float
                    the pick similar diameter for identifying gold
            and optional keys:
                min_n_locs_per_frame : float, range 0-1
                    the min percentage of frames with events in the pick
                    region to pick. default: 0.01
                max_n_locs_per_frame : float, range 0-1
                    the max percentage of frames with events in the pick
                    region to pick. default: 0.01
                min_rmsd : float
                    the minimum root mean square distance from pick center
                    to pick
                max_rmsd : float
                    the maximum root mean square distance from pick center
                    to pick
                n_plot_structures : int
                    the number of structures to plot
                display_pixelsize : float
                    the pixelsize for display in nm, default: 1
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "diameter": {
                "type": "float",
                "description": "The pick-similar diameter for identifying "
                "gold",
                "default": 2.0,
                "required": False,
            },
            "min_n_locs_per_frame": {
                "type": "float",
                "description": "Min percentage (0-1) of frames with events "
                "in the pick region to pick",
                "default": 0.01,
                "required": False,
            },
            "max_n_locs_per_frame": {
                "type": "float",
                "description": "Max percentage (0-1) of frames with events "
                "in the pick region to pick",
                "default": 0.01,
                "required": False,
            },
            "min_rmsd": {
                "type": "float",
                "description": "Minimum RMS distance from the pick center "
                "to pick",
                "required": False,
            },
            "max_rmsd": {
                "type": "float",
                "description": "Maximum RMS distance from the pick center "
                "to pick",
                "required": False,
            },
            "n_plot_structures": {
                "type": "int",
                "description": "Number of structures to plot",
                "required": False,
            },
            "display_pixelsize": {
                "type": "float",
                "description": "Pixel size for display in nm",
                "unit": "nm",
                "default": 1,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "similar_structures": {
                "type": "list",
                "description": "List of similar structure indices",
                "element_type": "int",
            },
        }

        return parameters_spec, results_spec

    def find_structures(self):
        """pick similar on clusters in nlocs/rmsd space.
        This may be useful for automated picking of origamis, and may
        help for defining parameters for finding gold

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                diameter : float
                    the pick similar diameter for identifying gold
            and optional keys:
                min_n_locs_per_frame : float
                    the percentage of frames with events in the pick
                    region below which there is noise. default: 0.01
                n_plot_structures : int
                    the number of structures to plot
                display_pixelsize : float
                    the pixelsize for display in nm, default: 1
                xi : float
                    the xi parameter for clustering. default 0.05
                min_cluster_size : float
                    the minimun cluster size (fract). default .05
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "diameter": {
                "type": "float",
                "description": "The pick-similar diameter for identifying "
                "gold",
                "required": True,
            },
            "min_n_locs_per_frame": {
                "type": "float",
                "description": "Percentage of frames with events in the pick "
                "region below which there is noise",
                "default": 0.01,
                "required": False,
            },
            "n_plot_structures": {
                "type": "int",
                "description": "Number of structures to plot",
                "required": False,
            },
            "display_pixelsize": {
                "type": "float",
                "description": "Pixel size for display in nm",
                "unit": "nm",
                "default": 1,
                "required": False,
            },
            "xi": {
                "type": "float",
                "description": "The OPTICS xi clustering parameter",
                "default": 0.05,
                "required": False,
            },
            "min_cluster_size": {
                "type": "float",
                "description": "Minimum cluster size as a fraction",
                "default": 0.05,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "structure_types": {
                "type": "list",
                "description": "Identified structure type classifications",
                "element_type": "int",
            },
        }

        return parameters_spec, results_spec

    def pick_origami(self):
        """Design-aware picking of origami structures.

        Loads an origami's designed geometry (a picasso design file, a
        regular grid, or an explicit site list), finds and picks the
        origami structures automatically, and tolerates a configurable
        number of missing docking sites.

        Parameters
        ----------
        i : int
            the index of the module
        parameters : dict
            with a design source (one of):
                design_file : str
                    path to a picasso design .yaml file
                geometry : dict
                    a grid {n_rows, n_cols, spacing_nm, angle} or an
                    explicit {sites_nm: [[x, y], ...]} layout
            and optional keys:
                pick_diameter_factor, min_n_locs_per_frame,
                max_n_locs_per_frame, min_rmsd, max_rmsd, allow_mirror,
                n_plot_structures, display_pixelsize, cluster_patterns and
                the pattern_* clustering parameters
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "design_file": {
                "type": "str",
                "description": "Path to a picasso design .yaml file",
                "extensions": [".yaml"],
                "required": False,
            },
            "geometry": {
                "type": "dict",
                "description": (
                    "Grid {n_rows, n_cols, spacing_nm, angle} or explicit "
                    "{sites_nm: [[x, y], ...]} layout"
                ),
                "required": False,
            },
            "pick_diameter_factor": {
                "type": "float",
                "description": (
                    "Pick diameter as a multiple of the origami size "
                    "(1.5 = 150%)"
                ),
                "min": 0.0,
                "default": 1.5,
                "required": False,
            },
            "min_n_locs_per_frame": {
                "type": ["float", "str"],
                "description": (
                    "Override the simulated min nlocs window (per-frame, or "
                    "quantile 'q..')"
                ),
                "required": False,
            },
            "max_n_locs_per_frame": {
                "type": ["float", "str"],
                "description": (
                    "Override the simulated max nlocs window (per-frame, or "
                    "quantile 'q..')"
                ),
                "required": False,
            },
            "min_rmsd": {
                "type": "float",
                "description": "Override the simulated min RMSD (camera px)",
                "unit": "px",
                "required": False,
            },
            "max_rmsd": {
                "type": "float",
                "description": "Override the simulated max RMSD (camera px)",
                "unit": "px",
                "required": False,
            },
            "allow_mirror": {
                "type": "bool",
                "description": "Allow a mirrored match to the design",
                "default": True,
                "required": False,
            },
            "n_plot_structures": {
                "type": "int",
                "description": "Number of representative structures to plot",
                "min": 0,
                "required": False,
            },
            "display_pixelsize": {
                "type": "float",
                "description": "Pixel size for display in nm, default: 1",
                "unit": "nm",
                "min": 0.0,
                "default": 1.0,
                "required": False,
            },
            "cluster_patterns": {
                "type": "bool",
                "description": (
                    "Cluster accepted structures by resolved geometry "
                    "(single spot / partial / full grid / aggregate) and "
                    "emit per-pattern picks + a summary"
                ),
                "default": False,
                "required": False,
            },
            "n_pattern_examples": {
                "type": "int",
                "description": (
                    "Representative structures rendered per pattern cluster "
                    "for the report (nearest the cluster centroid); 0 to skip"
                ),
                "min": 0,
                "default": 8,
                "required": False,
            },
            "pattern_eps_frac": {
                "type": "float",
                "description": (
                    "Docking-site subclustering neighbourhood as a fraction "
                    "of site spacing. Lower it if sites are merged / n_sites "
                    "is under-counted; raise it if a single site splits"
                ),
                "min": 0.0,
                "max": 0.5,
                "default": 0.2,
                "required": False,
            },
            "pattern_min_samples": {
                "type": "int",
                "description": (
                    "DBSCAN min_samples for docking-site subclustering (a "
                    "site needs at least this many localizations; values "
                    "below 2 are treated as 2)"
                ),
                "min": 2,
                "default": 7,
                "required": False,
            },
            "pattern_defect_grouping": {
                "type": "str",
                "description": (
                    "Lattice method: how to group on-lattice picks - "
                    "'completeness' (by number of occupied sites; a few "
                    "robust classes) or 'exact' (by the exact defect pattern)"
                ),
                "options": ["completeness", "exact"],
                "default": "completeness",
                "required": False,
            },
            "pattern_min_sites_frac": {
                "type": "float",
                "description": (
                    "Lattice method: min matched sites as a fraction of the "
                    "design nodes to be on-lattice"
                ),
                "min": 0.0,
                "max": 1.0,
                "default": 0.66,
                "required": False,
            },
            "contour_threshold": {
                "type": "float",
                "description": (
                    "Contour-detection threshold for finding candidate "
                    "origami footprints"
                ),
                "default": 2000,
                "required": False,
            },
            "n_plot_columns": {
                "type": "int",
                "description": (
                    "Number of columns in the representative-structures "
                    "plot grid"
                ),
                "min": 1,
                "default": 8,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "n_candidates": {
                "type": "int",
                "description": "Number of candidate origami footprints found",
            },
            "n_registered": {
                "type": "int",
                "description": (
                    "Candidates that passed the site-count prefilter and were "
                    "registered against the design template"
                ),
            },
            "n_accepted": {
                "type": "int",
                "description": "Number of accepted origami structures",
            },
            "n_sites_expected": {
                "type": "int",
                "description": "Expected docking sites per origami",
            },
            "grid_spacing_nm": {
                "type": "float",
                "description": "Design inter-site spacing used (nm)",
            },
            "n_picked_locs": {
                "type": "int",
                "description": "Number of localizations in accepted origamis",
            },
            "fp_picks_origami": {
                "type": "str",
                "description": (
                    "filepath to the picasso pick-region .yaml for accepted "
                    "origami footprints (Centers + Diameter)"
                ),
            },
            "fp_picks_dockingsites": {
                "type": "str",
                "description": (
                    "filepath to the picasso pick-region .yaml for all "
                    "resolved single docking sites (Centers + Diameter)"
                ),
            },
            "fp_picked_locs_origami": {
                "type": "str",
                "description": (
                    "filepath to the .hdf5 of picked localizations grouped "
                    "per accepted origami (one 'group' per origami)"
                ),
            },
            "fp_picked_locs_dockingsites": {
                "type": "str",
                "description": (
                    "filepath to the .hdf5 of picked localizations grouped "
                    "per resolved docking site (one 'group' per site)"
                ),
            },
            "fp_geometry_table": {
                "type": "str",
                "description": (
                    "filepath to the per-structure geometry table (.csv)"
                ),
            },
            "fp_phasespace": {
                "type": "str",
                "description": (
                    "filepath to the nlocs/rmsd candidate phase-space figure"
                ),
            },
            "fp_renderings": {
                "type": "list",
                "description": "filepaths to representative structure renders",
            },
            "n_pattern_clusters": {
                "type": "int",
                "description": (
                    "Number of geometry-pattern clusters discovered "
                    "(cluster_patterns only)"
                ),
            },
            "pattern_summary": {
                "type": "list",
                "description": (
                    "Per-pattern summary (label, n_structures, median "
                    "n_sites/n_locs/spacing); cluster_patterns only"
                ),
            },
            "fp_pattern_table": {
                "type": "str",
                "description": (
                    "filepath to the per-pattern summary table (.csv)"
                ),
            },
            "fp_pattern_picks": {
                "type": "dict",
                "description": (
                    "map of pattern label -> picasso pick-region .yaml for "
                    "that pattern's structures (cluster_patterns only)"
                ),
            },
            "fp_pattern_phasespace": {
                "type": "str",
                "description": (
                    "filepath to the phase-space figure coloured by "
                    "geometry pattern (cluster_patterns only)"
                ),
            },
            "fp_pattern_fit_space": {
                "type": "str",
                "description": (
                    "filepath to the lattice fit-quality phase space "
                    "(matched-site count vs template fit RMSE), coloured by "
                    "defect cluster (lattice method only)"
                ),
            },
            "fp_pattern_pairscore_space": {
                "type": "str",
                "description": (
                    "filepath to the registration-free pair-score phase "
                    "space (nlocs-per-frame vs lattice pair-score), coloured "
                    "by defect cluster (lattice method only)"
                ),
            },
            "fp_pattern_gate_panels": {
                "type": "str",
                "description": (
                    "filepath to the per-gate transparency panels (one "
                    "histogram per on-lattice gate with its threshold; "
                    "green = accepted) (lattice method only)"
                ),
            },
            "fp_pattern_feature_space": {
                "type": "str",
                "description": (
                    "filepath to the PCA descriptor-space figure coloured by "
                    "pattern cluster (cluster_patterns only)"
                ),
            },
            "fp_pattern_pairdist": {
                "type": "str",
                "description": (
                    "filepath to the per-cluster pairwise site-distance "
                    "signature figure (pairwise method only)"
                ),
            },
            "fp_pattern_site_nlocs_hist": {
                "type": "str",
                "description": (
                    "filepath to the per-cluster localizations-per-site "
                    "histogram (lattice method only)"
                ),
            },
            "fp_pattern_site_picks": {
                "type": "str",
                "description": (
                    "filepath to the picasso pick .yaml of the resolved "
                    "single docking sites of on-lattice structures "
                    "(lattice method only)"
                ),
            },
            "fp_pattern_sites_table": {
                "type": "str",
                "description": (
                    "filepath to the .csv of resolved single sites with their "
                    "design-node index / cluster / structure (lattice only)"
                ),
            },
            "n_pattern_sites": {
                "type": "int",
                "description": (
                    "number of resolved single docking sites exported "
                    "(lattice method only)"
                ),
            },
            "pattern_method": {
                "type": "str",
                "description": (
                    "which pattern-clustering method ran ('lattice' or "
                    "'pairwise')"
                ),
            },
            "fp_pattern_renderings": {
                "type": "dict",
                "description": (
                    "map of pattern label -> list of example structure "
                    "render filepaths (cluster_patterns only)"
                ),
            },
        }

        return parameters_spec, results_spec

    def undrift_from_picked(self):
        """Performs undrift from piced locs.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                fp_picked_locs : str
                    filepath to the picked locs to undrift from
                    (.hdf5 file of list of locs, with 'group' column
                     to describe picks)
            and optional keys:
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "fp_picked_locs": {
                "type": ["numpy.ndarray", "str"],
                "description": (
                    "Picks to undrift from: an hdf5 of grouped picked locs, "
                    "or a picasso pick-region .yaml (Centers + Diameter) "
                    "applied to the current locs"
                ),
                "extensions": [".hdf5", ".yaml", ".txt"],
                "required": True,
            },
            "interpolation_method": {
                "type": "str",
                "description": "Method for drift interpolation",
                "options": ["linear", "spline", "polynomial"],
                "default": "spline",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "drift_corrected": {
                "type": "numpy.ndarray",
                "description": "Drift correction vectors",
            },
        }

        return parameters_spec, results_spec

    def filter_locs(self):
        """Filter localizations to lie within a min-max range of a metric.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                field : str or list of str
                    the field(s) to filter on
            and optional keys:
                minval : dtype of field (or list of it)
                    the minimum value(s) to accept
                maxval : dtype of field (or list of it)
                    the maximum value(s) to accept
                mode : str
                    the mode of threshold application:
                     - absolute: minval and maxval are values
                        in units of the field
                     - zscore: minval and maxval are in units of
                        standard deviations from the mean
                        (-2, 2 means cut off at 2*std from mean)
                     - quantile: minval and maxval are quantiles
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "field": {
                "type": ["str", "list"],
                "description": "Field to filter by. One or list of columns in locs"
                " (e.g. 'photons', 'x', 'y', 'sx', 'sy')",
                "required": True,
            },
            "minval": {
                "type": ["float", "list"],
                "description": "Minimum filter cutoff value",
                "required": True,
            },
            "maxval": {
                "type": ["float", "list"],
                "description": "Maximum filter cutoff value",
                "required": True,
            },
            # "invert_filter": {
            #     "type": "bool",
            #     "description": "Whether to invert the filter logic",
            #     "default": False,
            #     "required": False,
            # },
            "mode": {
                "type": "str",
                "description": "Metric to apply filter values to",
                "options": [
                    "absolute",
                    "zscore",
                    "quantile",
                ],
                "default": "absolute",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "n_filtered": {
                "type": "int",
                "description": "Number of localizations after filtering",
                "min": 0,
            },
        }

        return parameters_spec, results_spec

    def filter_transient_binding(self):
        """Filter molecule positions (after clustering or Gaussian Mixture)
        for those who show transient binding. Specifically, the mean frame
        should not be at extreme positions
        (default, 0.1 > mean frame / nframes > 0.9), and std of frames
        (default: 0.3 > std frame).

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
            and optional keys:
                meanframe_cutoff : float (0-1, default .1)
                    filter out positions at more extreme temporal positions
                stdframe_cutoff : float
                    filter out positions with lower std than .16
                fp_locs : str
                    the filepath to the underlying localizations
                    (self.locs are centers). If given, these are filtered
                    as well and saved with the same filename in the current
                    results folder
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            # "frame_percentiles": {
            #     "type": "tuple",
            #     "description": "Min and max frame percentiles for filtering",
            #     "length": 2,
            #     "element_type": "float",
            #     "min": 0.0,
            #     "max": 100.0,
            #     "default": [10.0, 90.0],
            #     "required": True,
            # },
            # "binding_duration_range": {
            #     "type": "tuple",
            #     "description": "Min and max binding duration range",
            #     "length": 2,
            #     "element_type": "float",
            #     "required": False,
            # },
            "meanframe_cutoff": {
                "type": "float",
                "description": "filter out positions at more extreme temporal positions",
                "min": 0,
                "max": 1,
                "default": 0.1,
                "required": False,
            },
            "stdframe_cutoff": {
                "type": "float",
                "description": "filter out positions with lower standard deviation",
                "min": 0,
                # "max": 1,
                "default": 0.16,
                "required": False,
            },
            "fp_locs": {
                "type": "path",
                "description": "The filepath to localizations (self.locs should be the"
                " centers). If given, locs are filtered and saved as well.",
                "required": False,
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: the filepath to the underlying localizations (self.locs are centers). If given, these are filtered as well and saved with the same filename in the ...
                # Hint: type appears to be str
                # Hint: required = False (optional)
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "transient_events": {
                "type": "numpy.ndarray",
                "description": "Filtered transient binding events",
            },
        }

        return parameters_spec, results_spec

    def link_locs(self):
        """Link localizations.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                d_max : float
                    maximum distance to link [nm]
                tolerance : int
                    maximum transient dark time [frames]
            and optional keys:
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "d_max": {
                "type": "float",
                "description": "Maximum distance to link, in nm",
                "unit": "nm",
                "required": True,
            },
            "tolerance": {
                "type": "int",
                "description": "Maximum transient dark time, in frames",
                "unit": "frames",
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "linked_trajectories": {
                "type": "list",
                "description": "Linked localization trajectories",
                "element_type": "numpy.ndarray",
            },
        }

        return parameters_spec, results_spec

    def pairwise_module_executor(self):
        """Calls another module (as a sub-module) for all pairs in the
        channel_locs

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                module_name : str
                    the module to call
                param_target1 : str
                    parameter name of the first target to set for the
                    module
                param_target2 : str
                    parameter name of the second target to set for the
                    module
                module_kwargs : dict
                    the other arguments to the module
            and optional keys:
                result_scalar : str
                    the key to display in a heatmap as main result
                scalar_threshold : float
                    the saturation value in the heatmap
                scalar_minval : float
                    the minimum value for color in the heatmap
                result_fpfig : str or list of str
                    the key to the filepath of one or more figures
                    generated to display for documentation
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "module_name": {
                "type": "str",
                "description": "The module to call",
                "required": True,
            },
            "param_target1": {
                "type": "str",
                "description": "Parameter name of the first target to set "
                "for the module",
                "required": True,
            },
            "param_target2": {
                "type": "str",
                "description": "Parameter name of the second target to set "
                "for the module",
                "required": True,
            },
            "module_kwargs": {
                "type": "dict",
                "description": "The other arguments to the module",
                "required": False,
            },
            "xlabel": {
                "type": "str",
                "description": "Label for the x-axis of the heatmap",
                "required": True,
            },
            "ylabel": {
                "type": "str",
                "description": "Label for the y-axis of the heatmap",
                "required": True,
            },
            "result_scalar": {
                "type": "str",
                "description": "The key to display in a heatmap as main "
                "result",
                "required": False,
            },
            "scalar_threshold": {
                "type": "float",
                "description": "The saturation value in the heatmap",
                "required": False,
            },
            "scalar_minval": {
                "type": "float",
                "description": "The minimum value for color in the heatmap",
                "required": False,
            },
            "result_fpfig": {
                "type": ["str", "list"],
                "description": "The key to the filepath of one or more "
                "figures generated to display for documentation",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "pairwise_results": {
                "type": "dict",
                "description": "Results from pairwise module execution",
            },
        }

        return parameters_spec, results_spec

    def random_val(self):
        """Generate random values and plot for debugging and testing the
        pairwise module.

        Creates a random value and generates a test plot with random data
        for debugging purposes in pairwise module workflows.

        Parameters
        ----------
        i : int
            The index of the module in the workflow
        parameters : dict
            Required keys:
                xlabel : str
                    Label for the x-axis of the test plot
                ylabel : str
                    Label for the y-axis of the test plot
            Optional keys: (none)
        results : dict
            The results dictionary, updated with:
                random_val : float
                    A random value between 0 and 1
                fp_fig : str
                    Filepath to the generated test figure

        Returns
        -------
        parameters : dict
            Input parameters (unchanged)
        results : dict
            Updated results dictionary with random value and figure path
        """
        parameters_spec = {
            "xlabel": {
                "type": "str",
                "description": "Label for the x-axis of the test plot",
                "required": True,
            },
            "ylabel": {
                "type": "str",
                "description": "Label for the y-axis of the test plot",
                "required": True,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "random_val": {
                "type": "float",
                "description": "A random value between 0 and 1",
            },
            "fp_fig": {
                "type": "str",
                "description": "Filepath to the generated test figure",
            },
        }

        return parameters_spec, results_spec

    def labeling_efficiency_analysis(self):
        """Analyse for labeling efficiency.
        Perform 3 component SPINNA analysis for monomers and heterodimers
        of target (A) and reference (B). For the analysis, we enter a
        labeling efficiency of 1, yielding proportions of monomers and
        dimers as seen in the data. The real labeling efficiency is then

        Model:
        Binders A and B bind to an engineered construct A*-anchor-B*.
            A <-> A*-anchor-B* <-> B
        There are four possible configurations:
            A_only: AA*-anchor-B*
            AB: AA*-anchor-B*B
            B_only: A*-anchor-B*B
            None (invisible in data): A*-anchor-B*
        Number of total constructs with A, or B, respectively:
            #A_tot = #A_only + #AB
            #B_tot = #B_only + #AB

        Proportions can be given in terms of #structures, or in terms
        of #molecules, e.g.
        with proportions given in terms of #structures
         10 monomers, 10 dimers (20molecules in dimers) -> p_m = 50%, p_d=50%

        with proportions given in terms of #molecules
         10 monomers, 10 dimers (20molecules in dimers) -> p_m = 33%, p_d=66%

        in terms of #structures
        prop_A^S = #A_only / (#A_only + #B_only + #AB)
        prop_B^S = #B_only / (#A_only + #B_only + #AB)
        prop_AB^S = #AB / (#A_only + #B_only + #AB)
        in terms of #molecules
        prop_A^S = #A_only / (#A_only + #B_only + 2 #AB)
        prop_B^S = #B_only / (#A_only + #B_only + 2 #AB)
        prop_AB^S = 2 #AB / (#A_only + #B_only + 2 #AB)

        #AB = #anchor * LE_A * LE_B
        #A_tot = #anchor * LE_A
        #B_tot = #anchor * LE_B
        #A_only = #A_tot - #AB = #anchor * LE_A * (1 - LE_B)
        #B_only = #B_tot - #AB = #anchor * LE_B * (1 - LE_A)

        THUS, finally, the labeling efficiency can be calculated by

        with proportions given in terms of #structures
        LE_A = prop(AB) / (prop(B) + prop(AB))
        LE_B = prop(AB) / (prop(A) + prop(AB))

        with proportions given in terms of #molecules
        LE_A = prop(AB) / (2 * prop(B) + prop(AB))
        LE_B = prop(AB) / (2 * prop(A) + prop(AB))

        SPINNA outputs propportions in terms of #molecules, so the last
        formulae are used below.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                reference_name : str
                    the channgel_tag of the reference
                target_name : str
                    the channel_tag of the target queried for LE
                pair_distance: 10 # real distance of pair of tags in nm
                labeling_uncertainty : dict, channel tag to float
                    labeling uncertainty [nm]; good value is e.g. 5
                n_simulate : int
                    number of target molecules to be simulated;
                    good value is e.g. 50000
                density : dict, channel tag to float
                    density to simulate [nm^2 or nm^3];
                    area density if 2D; volume density if 3D
                granularity : int
                    the spinna granularity
                sim_repeats : int
                    number of simulation repeats, for noise reduction
            and optional keys:
                nn_nth : int
                    number of nearest neighbors to analyse
                    default: 1
                NND_bin : int
                    bin size (nm)
                    auto-calculated if None or 0
                NND_maxdist : int
                    maximum distance in histogram (nm)
                    auto-calculated if None or 0
        results : dict
            the results this function generates. This is created
            in the decorator wrapper
        """
        parameters_spec = {
            "target_name": {
                "type": "str",
                "description": "Name of target molecular species",
                "required": True,
            },
            "reference_name": {
                "type": "str",
                "description": "Name of reference species",
                "required": True,
            },
            # "efficiency_model": {
            #     "type": "str",
            #     "description": "Model for efficiency calculation",
            #     "options": ["poisson", "binomial", "maximum_likelihood"],
            #     "default": "maximum_likelihood",
            #     "required": False,
            # },
            "pair_distance": {
                "type": "int",
                "description": "Target-Reference pair distance [nm]",
                "unit": "nm",
                "default": 10,
                "required": True,
            },
            "pair_distance_screen": {
                "type": "dict",
                "required": False,
                "description": (
                    "Screen a range of pair distances instead of the "
                    "fixed value above; picasso fit_le picks the best-fit "
                    "separation. min/max/step in nm."
                ),
                "properties": {
                    "min": {
                        "type": "float",
                        "description": "Smallest distance [nm]",
                        "unit": "nm",
                        "min": 0.0,
                        "default": 5.0,
                    },
                    "max": {
                        "type": "float",
                        "description": "Largest distance [nm]",
                        "unit": "nm",
                        "min": 0.0,
                        "default": 20.0,
                    },
                    "step": {
                        "type": "float",
                        "description": (
                            "Step [nm]; defines the number of candidates"
                        ),
                        "unit": "nm",
                        "min": 0.1,
                        "default": 2.5,
                    },
                },
            },
            "labeling_uncertainty": {
                "type": "dict",
                "description": "Dictionary mapping from target/reference (tag) "
                "to labeling uncertainty [nm]",
                "unit": "nm",
                # "default": 5,
                "required": True,
            },
            "labeling_uncertainty_screen": {
                "type": "dict",
                "required": False,
                "description": (
                    "Screen a range of labeling uncertainties (applied to "
                    "both target and reference) instead of the fixed dict "
                    "above; picasso fit_le picks the best value per target. "
                    "min/max/step in nm."
                ),
                "properties": {
                    "min": {
                        "type": "float",
                        "description": "Range start [nm]",
                        "unit": "nm",
                        "min": 0.0,
                        "default": 2.0,
                    },
                    "max": {
                        "type": "float",
                        "description": "Range end [nm] (inclusive)",
                        "unit": "nm",
                        "min": 0.0,
                        "default": 12.0,
                    },
                    "step": {
                        "type": "float",
                        "description": (
                            "Step [nm]; defines the number of candidates"
                        ),
                        "unit": "nm",
                        "min": 0.1,
                        "default": 2.0,
                    },
                },
            },
            "density": {
                "type": "dict",
                "description": "Dictionary mapping from target/reference (tag) "
                "to molecular density [nm^-2 or nm^-3]",
                # "default": 5,
                "required": True,
            },
            "granularity": {
                "type": "int",
                "description": "The spinna granularity",
                "default": 100,
                "required": True,
            },
            "sim_repeats": {
                "type": "int",
                "description": "Number of simulation iterations",
                "default": 10,
                "required": True,
            },
            "nn_nth": {
                "type": "int",
                "description": "Neighbor up to which to evaluate",
                "default": 2,
                "required": False,
            },
            "NND_bin": {
                "type": "int",
                "description": "Bin size (nm). Auto-calculated if None or 0",
                "unit": "nm",
                "default": 0,
                "required": False,
            },
            "NND_maxdist": {
                "type": "int",
                "description": "Maximum distance in histogram (nm). Auto-calculated if None or 0.",
                "unit": "nm",
                "default": 0,
                "required": False,
            },
            "bootstrap": {
                "type": "bool",
                "description": "If True, also return the per-target "
                "labeling-efficiency std from bootstrap resampling",
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "labeling_efficiency": {
                "type": "float",
                "description": "Calculated labeling efficiency",
                "min": 0.0,
                "max": 1.0,
            },
            "best_pair_distance": {
                "type": "float",
                "description": (
                    "Best-fit pair distance [nm] (equals the input when "
                    "pair_distance_screen is not used)."
                ),
            },
            "best_labeling_uncertainty": {
                "type": "dict",
                "description": (
                    "Best-fit labeling uncertainty [nm] per fitted target."
                ),
            },
        }

        return parameters_spec, results_spec

    def conditional_branch(self):
        """Execute different sub-module sequences based on a condition.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
                condition : dict
                    condition dictionary with keys:
                        - "left": value or parameter command tuple
                        - "operator": str (>, <, >=, <=, ==, !=)
                        - "right": value or parameter command tuple
                    or logical condition with "and"/"or" keys
                if_true : list of tuples
                    list of (module_name, module_parameters) tuples
                    to execute if condition is True
                if_false : list of tuples
                    list of (module_name, module_parameters) tuples
                    to execute if condition is False
            optional keys:
                parameter_command_executor : ParameterCommandExecutor
                    if provided, will be used for resolving parameter
                    commands in condition values
        results : dict
            the results this function generates

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results including:
                - condition_result : bool
                - branch_taken : str ("if_true" or "if_false")
                - if_branch : dict of sub-module results
                - branch_modules : dict of flat-indexed results
        """
        parameters_spec = {
            "xlabel": {
                "type": "str",
                "description": "Label for the x-axis of the test plot",
                "required": True,
            },
            "ylabel": {
                "type": "str",
                "description": "Label for the y-axis of the test plot",
                "required": True,
            },
            "condition": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: condition dictionary with keys: or logical condition with \"and\"/\"or\" keys
                # Hint: type appears to be dict
                # Hint: required = True
            },
            "if_true": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: list of (module_name, module_parameters) tuples to execute if condition is True
                # Hint: type appears to be list
                # Hint: required = True
            },
            "if_false": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: list of (module_name, module_parameters) tuples to execute if condition is False
                # Hint: type appears to be list
                # Hint: required = True
            },
            "parameter_command_executor": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: if provided, will be used for resolving parameter commands in condition values
                # Hint: type appears to be ParameterCommandExecutor
                # Hint: required = False (optional)
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "random_val": {
                "type": "float",
                "description": "A random value between 0 and 1",
            },
            "fp_fig": {
                "type": "str",
                "description": "Filepath to the generated test figure",
            },
        }

        return parameters_spec, results_spec

    def branch(self):
        """Fan out into per-branch sub-workflows, then optionally re-join.

        Runs a shared prefix once, then runs ``branch_modules`` once per
        branch and finally ``join_modules`` once with the per-branch results
        pooled back together. ``branch_type="explicit"`` runs a fixed
        ``n_branches`` (per-branch differences via ("$branch", [...])
        overrides); ``"runtime"`` runs one branch per element of the list that
        ``branch_over`` resolves to at run time, exposing each element to the
        branch via the ("$branch_item", ...) token.

        Parameters
        ----------
        i : int
            the index of the module
        parameters : dict
            with required keys:
                branch_type : str
                    "explicit" (fixed n_branches) or "runtime" (count from a
                    resolved list).
                branch_modules : list of tuples
                    (module_name, module_parameters) run once per branch.
            with keys required by branch_type:
                n_branches : int
                    for "explicit": the number of branches.
                branch_over : value or command
                    for "runtime": resolves to a list L; one branch per
                    element; each branch reads L[branch_id] via
                    ("$branch_item", ...).
            with optional keys:
                branch_labels : list
                    explicit names for the branches.
                label_template : str
                    for "runtime": label format with {n} / {item}.
                join_modules : list of tuples
                    (module_name, module_parameters) run once after all
                    branches; may pool per-branch results via
                    ("$get_prior_result", "results, NN_branch, branches,
                    $all, MM_module, key").
                parameter_command_executor : ParameterCommandExecutor
                    injected by the runner to resolve sub-module commands.
        results : dict
            the results this function generates

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results including:
                - branch_type : str
                - labels : list of branch labels
                - branches : list of per-branch result dicts
                - join : dict of join-module results
                - topology : the executed module-path tree
        """
        parameters_spec = {
            "branch_type": {
                "type": "str",
                "options": ["explicit", "runtime"],
                "default": "explicit",
                "description": (
                    'Either "explicit" (fixed n_branches with per-branch '
                    '("$branch",[...]) overrides) or "runtime" (one branch per '
                    "element of the list branch_over resolves to)."
                ),
                "required": True,
            },
            "n_branches": {
                "type": "int",
                "description": (
                    'Number of branches (branch_type="explicit"). Each branch '
                    "runs the same modules; per-branch differences come from "
                    '("$branch", [v0, v1, ...]) parameter overrides.'
                ),
                "required": False,
                "min": 1,
                "visible_if": {"branch_type": ["explicit"]},
            },
            "branch_labels": {
                "type": "list",
                "description": (
                    "Optional names for the branches (branch_type="
                    '"explicit"), e.g. ["cell0", "cell1", "cell2"].'
                ),
                "required": False,
                "visible_if": {"branch_type": ["explicit"]},
            },
            "branch_modules": {
                "type": "list",
                "description": (
                    "List of (module_name, module_parameters) tuples run "
                    "once per branch."
                ),
                "required": True,
            },
            "branch_over": {
                "type": "list",
                "description": (
                    'For branch_type="runtime": a value or command (build one '
                    "with cmd) that resolves to a list at run time. The list "
                    "length sets the number of branches; each branch reads its "
                    'element via ("$branch_item",) in a sub-module parameter.'
                ),
                "required": False,
                "visible_if": {"branch_type": ["runtime"]},
            },
            "label_template": {
                "type": "str",
                "description": (
                    'For branch_type="runtime": optional label format string, '
                    'e.g. "cell{n:02d}" ({n} = branch index, {item} = the '
                    "resolved element)."
                ),
                "required": False,
                "visible_if": {"branch_type": ["runtime"]},
            },
            "join_modules": {
                "type": "list",
                "description": (
                    "Optional (module_name, module_parameters) tuples run "
                    "once after all branches to pool per-branch results."
                ),
                "required": False,
            },
            "parameter_command_executor": {
                "type": "ParameterCommandExecutor",
                "description": (
                    "Injected by the runner to resolve sub-module commands."
                ),
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "branch_type": {
                "type": "str",
                "description": 'The branch type ("explicit" or "runtime").',
            },
            "labels": {
                "type": "list",
                "description": "The branch labels.",
            },
            "branches": {
                "type": "list",
                "description": (
                    "Per-branch result dicts, each keyed by NN_module."
                ),
            },
            "join": {
                "type": "dict",
                "description": "The join-module results.",
            },
            "topology": {
                "type": "dict",
                "description": "The executed module-path tree.",
            },
        }

        return parameters_spec, results_spec

    def summarize_branches(self):
        """Summarize per-branch results as a figure.

        A general-purpose plotting/summary module, typically used as a
        ``branch`` join module: it renders a scalar result collected across
        branches (via ``$all``) as a box/strip plot ("replicates" mode) or
        against a per-branch argument ("screen" mode).

        Parameters
        ----------
        i : int
            the index of the module
        parameters : dict
            with optional keys:
                values : list or dict
                    one numeric value per branch (list), or a dict of
                    series-name -> list for several metrics on one figure.
                    Usually a ("$get_prior_result", "results, NN_branch,
                    branches, $all, MM_module, key") command. Omit it as a
                    branch join module to auto-summarize every numeric
                    per-branch result (small multiples, one metric each).
                labels : list
                    per-branch labels for x ticks / annotations (default: the
                    branch labels when auto-summarizing)
                x : list
                    per-branch argument values; enables "screen" mode
                mode : one of "auto", "replicates", "screen"
                xlabel, ylabel, title, filename : str
        results : dict
            the results this function generates

        Returns
        -------
        parameters : dict
            as input, potentially changed values, for consistency
        results : dict
            the analysis results including fp_fig, mode and stats
        """
        parameters_spec = {
            "values": {
                "type": "str",
                "description": (
                    "Optional. Leave empty as a branch join module: it then "
                    "auto-summarizes every numeric per-branch result (labels "
                    "come from the branch labels). Otherwise: one numeric value "
                    "per branch (a list), a dict of series-name -> list, or a "
                    '$get_prior_result over "results, NN_branch, branches, '
                    '$all, MM_module, key".'
                ),
                "required": False,
            },
            "labels": {
                "type": "str",
                "description": "Per-branch labels for the x axis.",
                "required": False,
            },
            "x": {
                "type": "str",
                "description": (
                    'Per-branch argument values; enables "screen" mode '
                    "(metric vs argument)."
                ),
                "required": False,
            },
            "mode": {
                "type": "options",
                "options": ["auto", "replicates", "screen"],
                "description": (
                    '"replicates" (box/strip over branches) or "screen" '
                    '(metric vs argument); "auto" chooses by whether x is set.'
                ),
                "default": "auto",
                "required": False,
            },
            "xlabel": {
                "type": "str",
                "description": "X-axis label.",
                "required": False,
            },
            "ylabel": {
                "type": "str",
                "description": "Y-axis label.",
                "required": False,
            },
            "title": {
                "type": "str",
                "description": "Figure title.",
                "required": False,
            },
            "filename": {
                "type": "str",
                "description": "Output figure filename.",
                "required": False,
            },
        }
        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "fp_fig": {
                "type": "str",
                "description": "Path to the generated summary figure.",
            },
            "mode": {
                "type": "str",
                "description": 'The display mode used ("replicates"/"screen").',
            },
            "stats": {
                "type": "dict",
                "description": "Per-series n/mean/std/min/max.",
            },
        }
        return parameters_spec, results_spec

    def resolution_analysis(self):
        """Perform resolution analysis using point pattern autocorrelation

        This method calculates the spatial resolution of localizations
        by computing a 2D autocorrelation function and fitting a Gaussian to
        extract resolution metrics. The analysis includes 2D Gaussian fitting,
        radial profile computation, and 1D Gaussian fitting to the radial profile.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with required keys:
            with optional keys:
                delta_r : float
                    grid spacing for autocorrelation (default: 5 nm)
                r_max : float
                    maximum radius for autocorrelation (default: 100 nm)
                batch_size : int or None
                    number of data points per batch for chunking (auto-calculated if None)
                n_processes : int or None
                    number of parallel processes (auto-detected if None, capped at 4)
                use_chunking : bool
                    enable memory-efficient chunking for large datasets (default: True)
                use_sparse : bool
                    use sparse matrices for very large grids (default: False)

        Results:
            resolution : float
                average resolution in nm (FWHM)
            sigma_x, sigma_y : float
                Gaussian standard deviations in x,y directions
            fwhm_x, fwhm_y : float
                Full-width half-maximum in x,y directions
            fit_quality : float
                R-squared goodness of fit
            autocorr_map : ndarray
                2D autocorrelation intensity map
            radial_profile : ndarray
                radial profile of autocorrelation
            radial_distances : ndarray
                distance values for radial profile
            resolution_radial : float
                resolution from radial Gaussian fit (FWHM)
            resolution_dblradial : float
                resolution from double Gaussian fit (FWHM)
            fig_resolution : str
                path to resolution plot
            fig_radial : str
                path to radial profile plot
        """
        parameters_spec = {
            "delta_r": {
                "type": "float",
                "description": "Grid spacing for autocorrelation (nm)",
                "unit": "nm",
                "default": 5.0,
                "required": False,
            },
            "r_max": {
                "type": "float",
                "description": "Maximum radius for autocorrelation (nm)",
                "unit": "nm",
                "default": 100.0,
                "required": False,
            },
            "batch_size": {
                "type": "int",
                "description": "Data points per batch for chunking "
                "(auto if None)",
                "required": False,
            },
            "n_processes": {
                "type": "int",
                "description": "Number of parallel processes (auto if None, "
                "capped at 4)",
                "required": False,
            },
            "use_chunking": {
                "type": "bool",
                "description": "Memory-efficient chunking for large datasets",
                "default": True,
                "required": False,
            },
            "use_sparse": {
                "type": "bool",
                "description": "Use sparse matrices for very large grids",
                "default": False,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "random_val": {
                "type": "float",
                "description": "A random value between 0 and 1",
            },
            "fp_fig": {
                "type": "str",
                "description": "Filepath to the generated test figure",
            },
            "resolution": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be float
            },
            "fit_quality": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be float
            },
            "autocorr_map": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be ndarray
            },
            "radial_profile": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be ndarray
            },
            "radial_distances": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be ndarray
            },
            "resolution_radial": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be float
            },
            "resolution_dblradial": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be float
            },
            "fig_resolution": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be str
            },
            "fig_radial": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be str
            },
        }

        return parameters_spec, results_spec

    def resolution_frc_spatial(self):
        """Calculate resolution using spatial FRC approach

        This method divides the FOV into spatial regions, computes FRC for each
        region independently, and averages the results. Benefits:
        - Lower memory usage (smaller images per region)
        - Better statistics through spatial averaging
        - Efficient multiprocessing (fully independent regions)
        - Preserves high spatial frequencies

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with optional keys:
                pixelsize_render : float
                    pixel size for rendered images in nm (default: 5 nm)
                smoothing_sigma : float or None
                    Gaussian smoothing sigma in pixels (default: None)
                threshold : float
                    FRC threshold for resolution cutoff (default: 1/7 ≈ 0.143)
                region_size : float
                    size of each spatial region in micrometers (default: 10.0 µm)
                min_locs_per_region : int
                    minimum localizations per region to process (default: 500)
                max_frc_range_nm : float or None
                    maximum FRC range in nm (default: None = full range)
                n_processes : int
                    number of parallel processes (default: 4)
                smoothing_window : float
                    moving average window size for FRC smoothing in 1/nm
                    (default: 0.005)

        Results:
            resolution_frc_spatial : float
                mean FRC-based resolution in nm
            resolution_std : float
                standard deviation across regions
            n_regions : int
                number of valid regions processed
            cutoff_frequency : float
                mean spatial frequency at resolution cutoff (1/nm)
            frc_curve_mean : ndarray
                mean FRC curve across regions
            frc_curve_std : ndarray
                std of FRC curves
            spatial_frequencies : ndarray
                spatial frequency values (1/nm)
            threshold : float
                threshold used
            fig_frc : str
                path to FRC curve plot
        """
        parameters_spec = {
            "pixelsize_render": {
                "type": "float",
                "description": "Pixel size for rendered images in nm",
                "unit": "nm",
                "default": 5.0,
                "required": False,
            },
            "smoothing_sigma": {
                "type": "float",
                "description": "Gaussian smoothing sigma in pixels "
                "(None = no smoothing)",
                "required": False,
            },
            "threshold": {
                "type": "float",
                "description": "FRC threshold for the resolution cutoff "
                "(default 1/7 ≈ 0.143)",
                "default": 1.0 / 7.0,
                "required": False,
            },
            "region_size": {
                "type": "float",
                "description": "Size of each spatial region in micrometers",
                "unit": "µm",
                "default": 10.0,
                "required": False,
            },
            "min_locs_per_region": {
                "type": "int",
                "description": "Minimum localizations per region to process",
                "default": 500,
                "required": False,
            },
            "max_frc_range_nm": {
                "type": "float",
                "description": "Maximum FRC range in nm (None = full range)",
                "unit": "nm",
                "required": False,
            },
            "n_processes": {
                "type": "int",
                "description": "Number of parallel processes",
                "default": 4,
                "required": False,
            },
            "smoothing_window": {
                "type": "float",
                "description": "Moving-average window size for FRC smoothing "
                "in 1/nm",
                "default": 0.005,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "random_val": {
                "type": "float",
                "description": "A random value between 0 and 1",
            },
            "fp_fig": {
                "type": "str",
                "description": "Filepath to the generated test figure",
            },
            "resolution_frc_spatial": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be float
            },
            "resolution_std": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be float
            },
            "n_regions": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be int
            },
            "cutoff_frequency": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be float
            },
            "frc_curve_mean": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be ndarray
            },
            "frc_curve_std": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be ndarray
            },
            "spatial_frequencies": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be ndarray
            },
            "threshold": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: description: FRC threshold for resolution cutoff (default: 1/7 ≈ 0.143)
                # Hint: type appears to be float
            },
            "fig_frc": {
                # TODO: Add type, description, min, max, default, required, step, extensions, properties
                # Hint: type appears to be str
            },
        }

        return parameters_spec, results_spec

    def resolution_decorr_spatial(self):
        """Estimate resolution using spatial image decorrelation.

        Divides the FOV into spatial regions and computes a
        decorrelation-based resolution per region using picasso 1.0's
        ``postprocess.decorrelation`` (true Descloux et al.). picasso
        renders the localizations internally and auto-sweeps pixel sizes,
        so no render/apodization/filter geometry is tuned here.

        Parameters
        ----------
        i : int
            the index of the module
        parameters: dict
            with optional keys:
                region_size : float
                    size of each spatial region in micrometers
                    (default: 10.0 µm)
                min_locs_per_region : int
                    minimum localizations per region to process
                    (default: 500)
                n_radii : int
                    number of decorrelation radii (default: 50, must be
                    >= 10)
                n_filters : int
                    number of high-pass filters (default: 10, must be
                    >= 2)

        Results:
            resolution_decorr_spatial : float
                mean decorrelation resolution over valid regions in nm
            resolution_std : float
                standard deviation across regions
            n_regions : int
                number of valid regions processed
            n_regions_total : int
                total number of regions tiled
            resolutions_per_region : ndarray
                per-region resolution values in nm
            fig_decorr : str
                path to the per-region resolution histogram
        """
        parameters_spec = {
            "xlabel": {
                "type": "str",
                "description": "Label for the x-axis of the test plot",
                "required": True,
            },
            "ylabel": {
                "type": "str",
                "description": "Label for the y-axis of the test plot",
                "required": True,
            },
            "region_size": {
                "type": "float",
                "description": ("Size of each spatial region in micrometers."),
                "unit": "um",
                "min": 0.0,
                "default": 10.0,
                "required": False,
            },
            "min_locs_per_region": {
                "type": "int",
                "description": (
                    "Minimum localizations per region to process."
                ),
                "min": 1,
                "default": 500,
                "required": False,
            },
            "n_radii": {
                "type": "int",
                "description": (
                    "Number of decorrelation radii (must be at least 10)."
                ),
                "min": 10,
                "default": 50,
                "required": False,
            },
            "n_filters": {
                "type": "int",
                "description": (
                    "Number of high-pass filters (must be at least 2)."
                ),
                "min": 2,
                "default": 10,
                "required": False,
            },
        }

        results_spec = {
            "start time": {
                "type": "str",
                "description": "Module execution start timestamp",
            },
            "end time": {
                "type": "str",
                "description": "Module execution end timestamp",
            },
            "duration": {
                "type": "float",
                "description": "Module execution duration in seconds",
                "min": 0.0,
            },
            "folder": {
                "type": "str",
                "description": "Output folder for module results",
            },
            "resolution_decorr_spatial": {
                "type": "float",
                "description": (
                    "Mean decorrelation resolution over valid regions in nm"
                ),
            },
            "resolution_std": {
                "type": "float",
                "description": "Standard deviation of resolution across regions",
            },
            "n_regions": {
                "type": "int",
                "description": "Number of valid regions processed",
            },
            "n_regions_total": {
                "type": "int",
                "description": "Total number of regions tiled",
            },
            "resolutions_per_region": {
                "type": "list",
                "description": "Per-region resolution values in nm",
            },
            "fig_decorr": {
                "type": "str",
                "description": (
                    "Filepath to the per-region resolution histogram"
                ),
            },
        }

        return parameters_spec, results_spec


# ``SlurmCommunicator`` moved to the Qt-free ``slurm_submit`` module so the
# WP-9 cluster-submit worker can reuse the SSH/sbatch transport without
# importing PyQt. Re-exported here so this module's call sites and the
# existing GUI tests (``gui.SlurmCommunicator(...)``) keep working unchanged.
from picasso_workflow.slurm_submit import (  # noqa: E402,F401
    SlurmCommunicator,
    apptainer_config,
    default_image_basename,
    resolve_cluster_image_path,
    resolve_pw_version,
)


class FilePathEditor(QtWidgets.QWidget):
    """Custom editor widget for file path selection with browse button."""

    editingFinished = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        # Set up the layout
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # Create line edit and button
        self.lineEdit = QtWidgets.QLineEdit(self)
        self.button = QtWidgets.QPushButton("Browse", self)
        self.button.setFocusPolicy(
            QtCore.Qt.FocusPolicy.NoFocus
        )  # Prevent focus issues

        # Add widgets to layout
        layout.addWidget(self.lineEdit)
        layout.addWidget(self.button)

        # Connect signals
        self.button.clicked.connect(self.browse)
        self.lineEdit.editingFinished.connect(self.on_edit_finished)

        # Track if we're in the browse dialog
        self._browsing = False

    def browse(self):
        """Open file dialog to select a file path."""
        self._browsing = True
        try:
            # Store current value in case widget gets deleted
            current_text = self.lineEdit.text()

            # Use window() to get the top-level window as a stable parent
            # This prevents memory issues with temporary editor widgets
            parent_window = self.window()

            # Open file dialog - this is a blocking call
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                parent_window,
                "Select File",
                current_text if current_text else "",
            )

            # Check if widget is still valid (might have been deleted during dialog)
            if path and not self.isHidden():
                try:
                    self.lineEdit.setText(os.path.normpath(path))
                    # Use QTimer to safely emit signal after returning to event loop
                    QtCore.QTimer.singleShot(0, self.editingFinished.emit)
                except RuntimeError:
                    # Widget was deleted, nothing we can do
                    pass
        finally:
            self._browsing = False

    def on_edit_finished(self):
        """Handle line edit finished signal, but not during browse."""
        if not self._browsing:
            self.editingFinished.emit()

    def setText(self, text):
        """Set the text in the line edit."""
        if text:
            self.lineEdit.setText(str(text))

    def text(self):
        """Get the current text from the line edit."""
        return self.lineEdit.text()


class DroppableLineEdit(QtWidgets.QLineEdit):
    """QLineEdit with drag-and-drop support for files from Finder/Explorer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            # Take the first file path
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    self.setText(url.toLocalFile())
                    break
            event.acceptProposedAction()
        else:
            super().dropEvent(event)


class DroppableFolderLineEdit(QtWidgets.QLineEdit):
    """QLineEdit for folder paths with drag-and-drop support.

    Dropping a folder populates the path with that folder; dropping a file
    populates it with the file's containing directory.
    """

    folderDropped = QtCore.pyqtSignal(str)  # Emits the dropped folder path

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            # Take the first dropped item
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    path = url.toLocalFile()
                    if not os.path.isdir(path):
                        # A file was dropped: use its containing directory
                        path = os.path.dirname(path)
                    path = os.path.normpath(path)
                    self.setText(path)
                    self.folderDropped.emit(path)
                    break
            event.acceptProposedAction()
        else:
            super().dropEvent(event)


class DroppableTableWidget(QtWidgets.QTableWidget):
    """QTableWidget with drag-and-drop support for files from Finder/Explorer."""

    filesDropped = QtCore.pyqtSignal(list)  # Emits list of file paths

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            paths = []
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    paths.append(url.toLocalFile())
            if paths:
                self.filesDropped.emit(paths)
            event.acceptProposedAction()
        else:
            event.ignore()


class DroppableTreeWidget(QtWidgets.QTreeWidget):
    """QTreeWidget with drag-and-drop support for files and internal moves."""

    filesDropped = QtCore.pyqtSignal(list, object)  # (file_paths, target_item)
    fileMoved = QtCore.pyqtSignal(object, object)  # (source_item, target_item)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self._drag_source_item = None

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            # External file drop
            event.acceptProposedAction()
        elif event.source() == self:
            # Internal drag
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls() or event.source() == self:
            # Get item under cursor for visual feedback
            item = self.itemAt(event.position().toPoint())
            if item:
                event.acceptProposedAction()
            else:
                event.ignore()
        else:
            event.ignore()

    def startDrag(self, supportedActions):
        """Store the source item when starting an internal drag."""
        items = self.selectedItems()
        if items:
            # Only allow dragging channel items (items with a parent)
            item = items[0]
            if item.parent() is not None:
                self._drag_source_item = item
                super().startDrag(supportedActions)
            else:
                self._drag_source_item = None
        else:
            self._drag_source_item = None

    def dropEvent(self, event):
        target_item = self.itemAt(event.position().toPoint())

        if event.mimeData().hasUrls():
            # External file drop
            paths = []
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    paths.append(url.toLocalFile())
            if paths and target_item:
                self.filesDropped.emit(paths, target_item)
                event.acceptProposedAction()
            else:
                event.ignore()
        elif event.source() == self and self._drag_source_item:
            # Internal move - only to channel items
            if target_item and target_item.parent() is not None:
                # Target is a channel item
                self.fileMoved.emit(self._drag_source_item, target_item)
                event.acceptProposedAction()
            else:
                event.ignore()
            self._drag_source_item = None
        else:
            event.ignore()


class FilePathDelegate(QtWidgets.QStyledItemDelegate):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_editor = None

    def createEditor(self, parent, option, index):
        editor = FilePathEditor(parent)
        # Keep a reference to prevent premature deletion
        self._current_editor = editor
        # Install event filter to prevent premature closure
        editor.installEventFilter(self)
        # Use functools.partial for cleaner signal connection
        editor.editingFinished.connect(
            functools.partial(self.commitAndCloseEditor, editor)
        )
        return editor

    def destroyEditor(self, editor, index):
        """Override to clean up our reference."""
        if self._current_editor == editor:
            self._current_editor = None
        super().destroyEditor(editor, index)

    def setEditorData(self, editor, index):
        value = index.model().data(index, QtCore.Qt.ItemDataRole.EditRole)
        if value:
            editor.setText(str(value))

    def setModelData(self, editor, model, index):
        # Check if editor is still valid
        try:
            text = editor.text()
            model.setData(index, text, QtCore.Qt.ItemDataRole.EditRole)
        except RuntimeError:
            pass  # Editor was deleted

    def updateEditorGeometry(self, editor, option, index):
        editor.setGeometry(option.rect)

    def commitAndCloseEditor(self, editor):
        # Check if editor still exists and is not browsing
        try:
            if hasattr(editor, "_browsing") and not editor._browsing:
                # Commit and close the editor
                self.commitData.emit(editor)
                self.closeEditor.emit(editor)
        except RuntimeError:
            pass  # Editor was already deleted

    def eventFilter(self, editor, event):
        """Prevent editor from closing when file dialog opens."""
        # Don't let focus out events close the editor if we're browsing
        if event.type() == QtCore.QEvent.Type.FocusOut:
            if hasattr(editor, "_browsing") and editor._browsing:
                return True  # Ignore the event
        return super().eventFilter(editor, event)


def dict_to_table(d, table):
    table.setRowCount(len(d))
    for row, (key, value) in enumerate(d.items()):
        key_item = QtWidgets.QTableWidgetItem(key)
        value_item = QtWidgets.QTableWidgetItem(value)
        table.setItem(row, 0, key_item)
        table.setItem(row, 1, value_item)


class ToolTipDelegate(QtWidgets.QStyledItemDelegate):
    def helpEvent(self, event, view, option, index):
        if event.type() == QEvent.Type.ToolTip:
            tooltip = index.data(Qt.ItemDataRole.ToolTipRole)
            if tooltip:
                QtWidgets.QToolTip.showText(event.globalPos(), tooltip)
                return True
        return super().helpEvent(event, view, option, index)


class ParameterWidgetInfo:
    """Container for parameter widget information."""

    def __init__(
        self,
        widget,
        cmd_button,
        row_widget,
        metadata,
        original_type,
        sub_parameters=None,
        toggle_function=None,
        summary_label=None,
        per_branch_checkbox=None,
        label=None,
        param_name=None,
        has_default=False,
        default_value=None,
        display_name=None,
        change_marker=None,
    ):
        """Initialize parameter widget info.

        Parameters
        ----------
        widget: The Qt widget for parameter input
        cmd_button: QPushButton for opening command dialog
        row_widget: Container QWidget for the row
        metadata: Parameter metadata dictionary
        original_type: Original type string ('int', 'float', 'bool', 'str', 'dict')
        sub_parameters: Dict of nested ParameterWidgetInfo for dict types (optional)
        toggle_function: Function to show/hide nested parameters (for dict types, optional)
        summary_label: QLabel below the row, showing per-channel values
            when the parameter is bound to a tile parameter column (optional)
        """
        self.widget = widget
        self.cmd_button = cmd_button
        self.row_widget = row_widget
        self.metadata = metadata
        self.original_type = original_type
        self.summary_label = summary_label
        # Checkbox to mark a parameter branch-specific; only shown while a
        # branch sub-module is being edited (set by _create_parameter_row).
        self.per_branch_checkbox = per_branch_checkbox
        self.sub_parameters = (
            sub_parameters or {}
        )  # For nested dict parameters
        self.toggle_function = (
            toggle_function  # For dict parameters with checkboxes
        )
        # Default/override toggle state (see _apply_param_default_state). A
        # parameter with a spec default starts in the "use default" state:
        # the widget is greyed/disabled and the value is omitted from the
        # generated workflow, so the code default applies. Clicking the label
        # switches to "override".
        self.label = label
        self.param_name = param_name
        self.has_default = has_default
        self.default_value = default_value
        # Label text: the parameter name plus its unit when the spec
        # declares one (e.g. "radius [nm]").
        self.display_name = display_name or param_name
        self.use_default = has_default
        # Amber "changed" marker shown when this parameter's behaviour/units
        # changed in a recent release (see PARAM_CHANGE_FLAGS). It is a
        # separate widget from the main label so _apply_param_default_state's
        # label restyling never clobbers it.
        self.change_marker = change_marker


class ParameterCmdDialog(QtWidgets.QDialog):
    """Dialog for selecting a command as parameter value."""

    def __init__(
        self,
        workflow_modules,
        module_descriptor,
        current_module_index=0,
        parent=None,
        param_name=None,
        current_value=None,
    ):
        """Initialize the prior result dialog.

        Parameters
        ----------
        workflow_modules: List of tuples (module_name, param_dict) from workflow
        module_descriptor: ModuleDescriptor instance to get result specs
        current_module_index: the index of the currently selected module
        parent: Parent widget
        param_name: Name of the module parameter being assigned. Shown in the
            title/help so it is clear the command fills this parameter, and
            used as the suggested name for a new per-channel column.
        current_value: The parameter's current value. If it is already a
            command tuple (e.g. ``("$$map", "min_locs", 10)``), the dialog
            opens pre-selected on that command so it can be reviewed/edited,
            and any stored per-channel values are shown.
        """
        super().__init__(parent)
        self.param_name = param_name
        self.current_value = current_value
        # Per-channel columns auto-created during this dialog session (by
        # selecting the parameter-named map option). Pruned on cancel if
        # still empty, so idle clicks don't leave stray columns behind.
        self._autocreated = set()
        title = "Select command for parameter value"
        if param_name:
            title = f"Set parameter '{param_name}'"
        self.setWindowTitle(title)
        self.setModal(True)
        self.workflow_modules = workflow_modules
        self.module_descriptor = module_descriptor
        self.current_module_index = current_module_index
        self.parent = parent

        layout = QtWidgets.QVBoxLayout(self)

        if param_name:
            heading = QtWidgets.QLabel(
                f"Assigning a value to parameter <b>{param_name}</b> of the "
                "module you selected."
            )
            heading.setTextFormat(Qt.TextFormat.RichText)
            heading.setWordWrap(True)
            layout.addWidget(heading)
            layout.addSpacing(6)

        # Timing selection
        layout.addWidget(QtWidgets.QLabel("Value collection timing:"))
        self.timing_group = QtWidgets.QButtonGroup(self)

        self.timing_before_radio = QtWidgets.QRadioButton(
            "Collect directly before module execution ($)"
        )
        self.timing_before_radio.setToolTip(
            "Resolve the value right before this module runs, inside the "
            "single-dataset workflow. Use for previous/prior results from "
            "earlier modules in the same workflow."
        )
        self.timing_start_radio = QtWidgets.QRadioButton(
            "Collect at start of workflow stage ($$)"
        )
        self.timing_start_radio.setToolTip(
            "Resolve the value when the workflow stage is set up (tiling). "
            "Required for per-channel map/index values, and for aggregation "
            "lists collected across all single-dataset runs."
        )
        self.timing_before_radio.setChecked(True)  # Default

        self.timing_group.addButton(self.timing_before_radio, 0)
        self.timing_group.addButton(self.timing_start_radio, 1)
        self.timing_group.buttonToggled.connect(self._on_timing_toggled)

        layout.addWidget(self.timing_before_radio)
        layout.addWidget(self.timing_start_radio)
        layout.addSpacing(10)

        # Command type selection
        layout.addWidget(QtWidgets.QLabel("Command type:"))
        self.command_combo = QtWidgets.QComboBox()
        self.command_combo.addItems(
            [
                "map",
                "index",
                "Previous Module Result",
                "Prior Result",
                "Branch item",
            ]
        )  # , "sum", "max", "min"])
        self.command_combo.setItemDelegate(ToolTipDelegate(self.command_combo))
        self.command_combo.currentIndexChanged.connect(
            self._on_command_changed
        )
        # Per-item tooltips (shown while hovering the dropdown entries).
        _cmd_tips = {
            0: "map: insert a per-channel value from the dataset table "
            "(filepath, #tags, or a Per-Channel Param).",
            1: "index: insert one element, by position, of a per-channel "
            "list column.",
            2: "Previous Module Result: reuse a result of the module "
            "immediately before this one.",
            3: "Prior Result: reuse a result of any earlier module, or "
            "collect it across all single-dataset runs as a list.",
            4: "Branch item: inside a runtime branch, insert this branch's "
            "element of the branch_over list.",
        }
        _cmd_model = self.command_combo.model()
        for _i, _tip in _cmd_tips.items():
            _cmd_model.setData(
                _cmd_model.index(_i, 0), _tip, Qt.ItemDataRole.ToolTipRole
            )
        layout.addWidget(self.command_combo)
        layout.addSpacing(10)

        # Container for dynamic widgets
        self.dynamic_widget = QtWidgets.QWidget()
        self.dynamic_layout = QtWidgets.QVBoxLayout(self.dynamic_widget)
        self.dynamic_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.dynamic_widget)

        # Create widgets for "Prior Result" mode
        self.prior_mode = QtWidgets.QButtonGroup(self)
        self.prior_thisstage = QtWidgets.QRadioButton(
            "Result from current stage"
        )
        self.prior_thisstage.setToolTip(
            "Reference a result produced by a module in the current "
            "workflow stage."
        )
        self.prior_singlestage_list = QtWidgets.QRadioButton(
            "Create list from the single stage entries"
        )
        self.prior_singlestage_list.setToolTip(
            "Collect this result across all single-dataset runs into a list "
            "(uses $all) - typically referenced from an aggregation module."
        )
        self.prior_thisstage.setChecked(True)  # Default

        self.prior_mode.addButton(self.prior_thisstage, 0)
        self.prior_mode.addButton(self.prior_singlestage_list, 1)
        self.prior_mode.buttonToggled.connect(self._on_prior_mode_selected)

        self.module_label = QtWidgets.QLabel("Select module:")
        self.module_combo = QtWidgets.QComboBox()
        for i, (module_name, params) in enumerate(workflow_modules):
            self.module_combo.addItem(f"{i:02d}: {module_name}")
        self.module_combo.currentIndexChanged.connect(self._on_module_selected)

        self.result_label = QtWidgets.QLabel("Select result:")
        self.result_combo = QtWidgets.QComboBox()
        self.result_combo.currentIndexChanged.connect(self._on_result_selected)
        self.result_combo.setPlaceholderText("Select a result")

        # modify_vlayout = QtWidgets.QVBoxLayout()
        # self.modify_widget = QtWidgets.QWidget()
        # self.modify_widget.setLayout(modify_vlayout)
        self.modify_label = QtWidgets.QLabel("Modify result:")
        # modify_vlayout.addWidget(self.modify_label)
        # modify_hlayout = QtWidgets.QHBoxLayout()
        # modify_hwidget = QtWidgets.QWidget()
        # modify_hwidget.setLayout(modify_hlayout)
        self.modify_combo = QtWidgets.QComboBox()
        self.modify_combo.addItems(
            ["", "multiply", "divide", "add", "subtract"]
        )
        self.modify_combo.setToolTip(
            "Optionally apply an arithmetic operation to the fetched value, "
            "e.g. multiply a NeNa value by 2."
        )
        self.modify_combo.currentIndexChanged.connect(
            self._on_modify_operator_selected
        )
        # modify_hlayout.addWidget(self.modify_combo)
        self.modify_value = QtWidgets.QDoubleSpinBox()
        self.modify_value.valueChanged.connect(self._on_modify_value_changed)
        # modify_hlayout.addWidget(self.modify_value)

        # Map/index keys: the built-in tile parameters plus any per-channel
        # columns the user has declared in the dataset tree, so a module
        # parameter can be bound to a per-channel value. When the dialog has
        # a live parent window we also offer a sentinel entry that creates a
        # new per-channel column on the fly.
        self._builtin_keys = ["filepath", "#tags"]
        self._has_tree = hasattr(parent, "register_tile_param") and hasattr(
            parent, "tree_data"
        )

        # Create widgets for "map" mode
        self.map_label = QtWidgets.QLabel("Map option:")
        self.map_combo = QtWidgets.QComboBox()
        self.map_combo.setToolTip(
            "Dataset-table column to read this channel's value from. The "
            "current parameter is offered as a ready-made per-channel column; "
            "selecting it lets you fill one value per channel below."
        )
        self.map_combo.currentTextChanged.connect(self._on_map_option)

        # Optional default, emitted as the third tuple element so the spec
        # stays reusable when a deployment does not define this column.
        self.map_default_label = QtWidgets.QLabel(
            "Default (optional, used when a channel omits this value):"
        )
        self.map_default = QtWidgets.QLineEdit()
        self.map_default.setPlaceholderText("e.g. 10 or 'auto'")
        self.map_default.setToolTip(
            "Value used when a channel leaves this blank or the column is "
            "absent. Emitted as the third element: ('$$map', key, default)."
        )
        self.map_default.textChanged.connect(self._on_map_default_changed)

        # Inline per-channel value editor: for a user-declared column, enter
        # one value per channel here instead of visiting the separate
        # 'Per-Channel Params…' dialog.
        self.map_values_label = QtWidgets.QLabel("Per-channel values:")
        self.map_values_table = QtWidgets.QTableWidget(0, 2)
        self.map_values_table.setHorizontalHeaderLabels(["channel", "value"])
        self.map_values_table.setMaximumHeight(160)
        self.map_values_table.itemChanged.connect(self._on_map_value_changed)
        # Clarify that these values are stored separately from the command.
        self.map_values_hint = QtWidgets.QLabel(
            "Saved to the dataset table and substituted per channel at run "
            "time. The assembled command only references the column; blank "
            "cells use the default."
        )
        self.map_values_hint.setWordWrap(True)
        self.map_values_hint.setStyleSheet(
            "QLabel { color: gray; font-style: italic; }"
        )

        # Create widgets for "index" mode
        self.index_label = QtWidgets.QLabel("Index option:")
        self.index_combo = QtWidgets.QComboBox()
        self.index_combo.currentTextChanged.connect(self._on_index_option)

        # Populate both key dropdowns (and their sentinel).
        self._rebuild_key_combos()
        self.index_spin = QtWidgets.QSpinBox()
        self.index_spin.setMinimum(0)
        self.index_spin.setValue(0)
        self.index_spin.setToolTip(
            "0-based position to read from the selected list column."
        )
        self.index_spin.valueChanged.connect(self._on_index_spin)

        # Branch-item command widgets (runtime branches).
        self.branch_item_label = QtWidgets.QLabel(
            "Key/index into the branch item (optional):"
        )
        self.branch_item_key = QtWidgets.QLineEdit()
        self.branch_item_key.setPlaceholderText(
            "empty = whole item; else a dict key or list index"
        )
        self.branch_item_key.setToolTip(
            "Leave empty to use this branch's whole item. Give a dict key or "
            "a list index to read one field of it."
        )
        self.branch_item_key.textChanged.connect(self._refresh_command)

        layout.addWidget(QtWidgets.QLabel("Assembled Command:"))
        self.command_result = QtWidgets.QLineEdit()
        layout.addSpacing(10)
        layout.addWidget(self.command_result)

        # Contextual help panel: explains the current command-type / timing
        # choice with a concrete example, and flags mismatched timing. Placed
        # directly below the assembled command; kept in sync by
        # _refresh_command() -> _update_help().
        self.help_label = QtWidgets.QLabel()
        self.help_label.setWordWrap(True)
        self.help_label.setTextFormat(Qt.TextFormat.RichText)
        self.help_label.setStyleSheet(
            "QLabel { background: rgba(127, 127, 127, 0.12);"
            " padding: 8px; border-radius: 4px; }"
        )
        layout.addSpacing(6)
        layout.addWidget(self.help_label)
        layout.addSpacing(10)

        # Initialize with first command type
        self._on_command_changed(0)

        # If the parameter already holds a command, open on it.
        self._prepopulate()

        # Buttons
        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _on_timing_toggled(self, button, checked):
        self._refresh_command()

    def _on_map_option(self, option):
        # Selecting the parameter-named option creates its per-channel column
        # on the fly. Selecting any user column loads its stored default into
        # the field (field <- column); editing the field is handled below.
        name = self.map_combo.currentText()
        self._ensure_param_column(name)
        if self._has_tree and name in self._user_columns():
            self._load_default_field(name)
        self._rebuild_value_table()
        self._refresh_command()

    def _on_map_default_changed(self, text):
        # Editing the Default field writes through to the selected column
        # (field -> column), so blank cells in the table resolve to it.
        self._sync_column_default()
        self._rebuild_value_table()
        self._refresh_command()

    def _load_default_field(self, name):
        """Load the column's stored default into the Default field."""
        entry = self.parent.tree_data["tile_params"].get(name)
        default = entry["default"] if entry else None
        if default is None:
            text = ""
        elif isinstance(default, str):
            text = repr(default)
        else:
            text = str(default)
        self.map_default.blockSignals(True)
        self.map_default.setText(text)
        self.map_default.blockSignals(False)

    def _on_index_option(self, option):
        self._refresh_command()

    def _on_index_spin(self, value):
        self._refresh_command()

    def _prepopulate(self):
        """Open on the parameter's existing command, if it has one.

        Parses a ``("$…cmd", key, [default])`` value and pre-selects the
        matching command type, key, default and timing. Map/index (the
        per-channel commands) are fully restored, including showing the
        stored per-channel values; other command types are restored to the
        command type and timing.
        """
        val = self.current_value
        # $branch_item is a per-branch marker (not a $/$$ timing command) and
        # may be a length-1 tuple, so handle it before the generic parse.
        if (
            isinstance(val, tuple)
            and len(val) >= 1
            and val[0] == "$branch_item"
        ):
            self._select_command("Branch item")
            if len(val) >= 2:
                self.branch_item_key.blockSignals(True)
                self.branch_item_key.setText(str(val[1]))
                self.branch_item_key.blockSignals(False)
            self._refresh_command()
            return
        if not (
            isinstance(val, tuple)
            and len(val) >= 2
            and isinstance(val[0], str)
            and val[0].startswith("$")
        ):
            return
        head = val[0]
        start = head.startswith("$$")
        sign = "$$" if start else "$"
        rest = head[len(sign) :]
        cmd = rest.split(" ")[0]

        radio = self.timing_start_radio if start else self.timing_before_radio
        radio.setChecked(True)

        if cmd == "map":
            self._select_command("map")
            self._preselect_key(self.map_combo, val[1])
            if len(val) > 2:
                d = val[2]
                self.map_default.blockSignals(True)
                self.map_default.setText(
                    repr(d) if isinstance(d, str) else str(d)
                )
                self.map_default.blockSignals(False)
            # Run the normal selection flow (create/lookup column, load the
            # default field, fill the per-channel value table).
            self._on_map_option(val[1])
        elif cmd == "index":
            self._select_command("index")
            self._preselect_key(self.index_combo, val[1])
            parts = rest.split(" ")
            if len(parts) > 1:
                try:
                    self.index_spin.setValue(int(parts[1]))
                except ValueError:
                    pass
        elif cmd == "get_previous_module_result":
            self._select_command("Previous Module Result")
        elif cmd == "get_prior_result":
            self._select_command("Prior Result")
        self._refresh_command()

    def _select_command(self, text):
        idx = self.command_combo.findText(text)
        if idx >= 0:
            self.command_combo.setCurrentIndex(idx)

    def _preselect_key(self, combo, key):
        combo.blockSignals(True)
        if combo.findText(key) < 0:
            combo.addItem(key)
        combo.setCurrentText(key)
        combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Per-channel column creation and inline value editing (map mode)
    # ------------------------------------------------------------------
    def _user_columns(self):
        """Names of user-declared per-channel columns (not the built-ins)."""
        if not self._has_tree:
            return []
        return list(self.parent.tree_data.get("tile_params", {}))

    def _rebuild_key_combos(self, select=None):
        """Repopulate both key dropdowns from the current column set.

        The map dropdown additionally offers the current parameter name as a
        ready-made per-channel column (created on selection). The index
        dropdown lists only built-ins and already-declared columns.

        Parameters
        ----------
        select : str, optional
            Key to select in both dropdowns after rebuilding.
        """
        base = list(self._builtin_keys) + self._user_columns()
        map_keys = list(base)
        if (
            self._has_tree
            and self.param_name
            and self.param_name not in map_keys
        ):
            map_keys.append(self.param_name)
        for combo, keys in (
            (self.map_combo, map_keys),
            (self.index_combo, base),
        ):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(keys)
            if select is not None:
                idx = combo.findText(select)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    def _ensure_param_column(self, name):
        """Create the parameter-named per-channel column if newly selected.

        Selecting the map option named after this parameter (offered even
        before the column exists) lazily registers a per-channel column so
        its values can be entered inline. Tracked for cleanup on cancel.
        """
        if (
            not self._has_tree
            or not self.param_name
            or name != self.param_name
            or name in self._user_columns()
        ):
            return
        try:
            self.parent.register_tile_param(
                name, "channel", self._coerce_default()
            )
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Invalid column", str(e))
            return
        self._autocreated.add(name)
        self._rebuild_key_combos(select=name)

    def reject(self):
        """Cancel, pruning per-channel columns auto-created but left empty."""
        if self._has_tree:
            tile_params = self.parent.tree_data.get("tile_params", {})
            for name in list(self._autocreated):
                entry = tile_params.get(name)
                if entry is not None and not entry["values"]:
                    self.parent.unregister_tile_param(name)
        super().reject()

    def _coerce_default(self):
        """The Default field as a Python value (or None if blank)."""
        import ast

        text = self.map_default.text().strip()
        if not text:
            return None
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text

    def _sync_column_default(self):
        """Store the Default field as the selected column's default.

        Keeps a single notion of "default": the value emitted in the command
        and used for blank cells in the value table below.
        """
        name = self.map_combo.currentText()
        if self._has_tree and name in self._user_columns():
            self.parent.tree_data["tile_params"][name][
                "default"
            ] = self._coerce_default()

    def _rebuild_value_table(self):
        """Fill the per-channel value table for the selected map column."""
        table = self.map_values_table
        table.blockSignals(True)
        try:
            table.setRowCount(0)
            name = self.map_combo.currentText()
            user_cols = self._user_columns()
            is_user = name in user_cols
            self.map_values_label.setVisible(is_user)
            self.map_values_hint.setVisible(is_user)
            table.setVisible(is_user)
            if not is_user:
                return
            channels = self.parent.tree_data.get("channels", [])
            table.setHorizontalHeaderLabels(["channel", name])
            table.setRowCount(len(channels))
            for r, ch in enumerate(channels):
                key = QtWidgets.QTableWidgetItem(ch)
                key.setFlags(key.flags() & ~Qt.ItemFlag.ItemIsEditable)
                table.setItem(r, 0, key)
                val = self.parent.resolve_tile_param(name, None, ch)
                item = QtWidgets.QTableWidgetItem(
                    "" if val is None else str(val)
                )
                item.setData(Qt.ItemDataRole.UserRole, ch)
                table.setItem(r, 1, item)
            table.resizeColumnsToContents()
        finally:
            table.blockSignals(False)

    def _on_map_value_changed(self, item):
        ch = item.data(Qt.ItemDataRole.UserRole)
        if ch is None:
            return
        name = self.map_combo.currentText()
        if name not in self._user_columns():
            return
        if item.text().strip() == "":
            self.parent.unset_tile_param_value(name, ch)
        else:
            self.parent.set_tile_param_value(
                name, self._coerce_default_text(item.text()), ch
            )

    @staticmethod
    def _coerce_default_text(text):
        """Parse a table entry as a Python literal, else keep it as text."""
        import ast

        text = text.strip()
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text

    def _on_command_changed(self, index):
        """Handle command type change and update dynamic layout.

        Parameters
        ----------
        index: Index of selected command type
        """
        command_type = self.command_combo.currentText()

        # Clear dynamic layout
        while self.dynamic_layout.count():
            item = self.dynamic_layout.takeAt(0)
            if item.widget():
                item.widget().setParent(None)

        if command_type == "map":
            # Show map option widgets
            self.dynamic_layout.addWidget(self.map_label)
            self.dynamic_layout.addWidget(self.map_combo)
            self.dynamic_layout.addWidget(self.map_default_label)
            self.dynamic_layout.addWidget(self.map_default)
            self.dynamic_layout.addWidget(self.map_values_label)
            self.dynamic_layout.addWidget(self.map_values_table)
            self.dynamic_layout.addWidget(self.map_values_hint)
            self._rebuild_value_table()
        elif command_type == "index":
            self.dynamic_layout.addWidget(self.index_label)
            self.dynamic_layout.addWidget(self.index_combo)
            self.dynamic_layout.addWidget(self.index_spin)
        elif command_type == "Prior Result":
            # Show module and result selection widgets
            self.dynamic_layout.addWidget(self.prior_thisstage)
            self.dynamic_layout.addWidget(self.prior_singlestage_list)
            self.dynamic_layout.addWidget(self.module_label)
            self.dynamic_layout.addWidget(self.module_combo)
            self.dynamic_layout.addWidget(self.result_label)
            self.dynamic_layout.addWidget(self.result_combo)
            # self.dynamic_layout.addWidget(self.modify_widget)
            self.dynamic_layout.addWidget(self.modify_label)
            self.dynamic_layout.addWidget(self.modify_combo)
            self.dynamic_layout.addWidget(self.modify_value)

            # Populate results for initially selected module
            self._on_module_selected(self.module_combo.currentIndex())
        elif command_type == "Previous Module Result":
            self.dynamic_layout.addWidget(self.result_label)
            self.dynamic_layout.addWidget(self.result_combo)
            # self.dynamic_layout.addWidget(self.modify_widget)
            self.dynamic_layout.addWidget(self.modify_label)
            self.dynamic_layout.addWidget(self.modify_combo)
            self.dynamic_layout.addWidget(self.modify_value)
            # Populate results for previous module
            if self.current_module_index > 0:
                self._on_module_selected(self.current_module_index - 1)
        elif command_type == "Branch item":
            self.dynamic_layout.addWidget(self.branch_item_label)
            self.dynamic_layout.addWidget(self.branch_item_key)
        # For sum, max, min commands, also show module/result selection
        elif command_type in ["sum", "max", "min"]:
            self.dynamic_layout.addWidget(self.module_label)
            self.dynamic_layout.addWidget(self.module_combo)
            self.dynamic_layout.addWidget(self.result_label)
            self.dynamic_layout.addWidget(self.result_combo)

            # Populate results for initially selected module
            self._on_module_selected(self.module_combo.currentIndex())

        self._refresh_command()

    def _on_prior_mode_selected(self, button, checked):
        self.module_combo.blockSignals(True)
        self.module_combo.clear()
        if self.prior_singlestage_list.isChecked():
            workflow_modules = self.parent.single_workflow_modules
        else:
            workflow_modules = self.workflow_modules

        for i, (module_name, params) in enumerate(workflow_modules):
            self.module_combo.addItem(f"{i:02d}: {module_name}")
        self.module_combo.blockSignals(False)

        # Reset to first module when switching lists to prevent index mismatch
        if self.module_combo.count() > 0:
            self.module_combo.setCurrentIndex(0)
            self._on_module_selected(0)

        self._refresh_command()

    def _on_module_selected(self, index):
        """Populate result combo box when module is selected.

        Parameters
        ----------
        index: Index of selected module in workflow
        """
        if self.prior_singlestage_list.isChecked():
            workflow_modules = self.parent.single_workflow_modules
        else:
            workflow_modules = self.workflow_modules

        # Bounds check and auto-correct invalid index
        if index < 0 or index >= len(workflow_modules):
            if len(workflow_modules) > 0:
                index = 0
                self.module_combo.setCurrentIndex(0)
            else:
                self.result_combo.clear()
                self.result_combo.addItem("(no modules available)")
                return

        module_name = workflow_modules[index][0]

        # Clear current results
        self.result_combo.clear()

        # Get results spec from module descriptor
        try:
            desc_fun = getattr(self.module_descriptor, module_name, None)
            if desc_fun and callable(desc_fun):
                _, results_spec = desc_fun()

                # Populate combo box with result names
                if results_spec:
                    for result_name in results_spec.keys():
                        self.result_combo.addItem(result_name)
                else:
                    self.result_combo.addItem("(no results defined)")
            else:
                self.result_combo.addItem("(module not found)")
        except Exception as e:
            self.result_combo.addItem(f"(error: {str(e)})")

        self._refresh_command()

    def _on_result_selected(self, index):
        self._refresh_command()

    def _on_modify_value_changed(self, value):
        self._refresh_command()

    def _on_modify_operator_selected(self, index):
        self._refresh_command()

    def _refresh_command(self):
        """Update the assembled command and the contextual help text."""
        self.command_result.setText(self.get_command())
        self._update_help()

    def _update_help(self):
        """Explain the current command-type / timing choice in context.

        Adapts to the selected command type and the ``$`` / ``$$`` timing,
        shows a concrete example, and flags a timing that is unusual for the
        chosen command.
        """
        command_type = self.command_combo.currentText()
        start = self.timing_start_radio.isChecked()

        target = (
            f"parameter <code>{self.param_name}</code>"
            if self.param_name
            else "this parameter"
        )
        if command_type == "Branch item":
            self.help_label.setText(
                "<b>Branch item</b> inserts, for each branch of a "
                '<code>branch_type="runtime"</code> branch, that branch\'s '
                "element of the <code>branch_over</code> list. Leave the key "
                "empty for the whole item, or give a dict key / list index to "
                "read one field.<br><br>Example: "
                "<code>('$branch_item',)</code> or "
                "<code>('$branch_item', 'nth')</code><br>"
                "Timing does not apply: it is resolved per branch."
            )
            return
        if command_type == "map":
            body = (
                f"<b>Map</b> gives each channel its own value for {target}, "
                "read from a dataset-table column. Pick a built-in column "
                "(<code>filepath</code>, <code>#tags</code>) or the option "
                "named after this parameter to create a per-channel column "
                "and type its values in the table below. The optional default "
                "is used when a channel is left blank or the column is "
                "absent, so the spec stays reusable."
            )
            example = "('$$map', 'min_locs', 10)"
            want_start = True
        elif command_type == "index":
            body = (
                "<b>Index</b> inserts one element, by position, of a "
                "per-channel list column. Use it when a column holds a list "
                "per channel and you need a fixed element."
            )
            example = "('$$index 0', 'filepath')"
            want_start = True
        elif command_type == "Previous Module Result":
            body = (
                "<b>Previous Module Result</b> reuses a value produced by "
                "the module <i>immediately before</i> this one in the same "
                "workflow. Pick the result name; optionally apply an "
                "arithmetic modifier."
            )
            example = "('$get_previous_module_result *2', 'nena')"
            want_start = False
        else:  # Prior Result
            if self.prior_singlestage_list.isChecked():
                body = (
                    "<b>Prior Result (list across runs)</b> collects the "
                    "chosen result from <i>every</i> single-dataset run into "
                    "a list (uses <code>$all</code>). Reference it from an "
                    "aggregation module to gather per-channel results."
                )
                example = (
                    "('$$get_prior_result', 'all_results, single_dataset, "
                    "$all, 03_localize, locs')"
                )
                want_start = True
            else:
                body = (
                    "<b>Prior Result (current stage)</b> reuses a value from "
                    "any earlier module in this workflow stage. Pick the "
                    "module and its result; optionally apply an arithmetic "
                    "modifier."
                )
                example = "('$get_prior_result', 'results, 03_localize, locs')"
                want_start = False

        timing_word = "start of stage ($$)" if want_start else "before ($)"
        note = f"Recommended timing: <b>{timing_word}</b>."
        if want_start and not start:
            note += (
                " &nbsp;&#9888; This command needs <b>start of stage "
                "($$)</b> to resolve correctly."
            )
        elif not want_start and start:
            note += (
                " &nbsp;&#9888; This command usually uses <b>before ($)</b> "
                "timing."
            )

        self.help_label.setText(
            f"{body}<br><br>Example: <code>{example}</code><br>{note}"
        )

    # def get_selection(self):
    #     """Get the selected module index, result name, command type, and timing.

    #     Returns:
    #         tuple: For "map" command: (None, map_option: str, "map", timing: str)
    #                For other commands: (module_index: int, result_name: str, command_type: str, timing: str)
    #                command_type is "map", "Prior Result", "sum", "max", or "min"
    #                timing is either "before" or "start"
    #                map_option is "filepath" or "#tags"
    #     """
    #     command_type = self.command_combo.currentText()
    #     timing = "before" if self.timing_before_radio.isChecked() else "start"

    #     if command_type == "map":
    #         # For map command, return map option instead of module/result
    #         map_option = self.map_combo.currentText()
    #         return None, map_option, command_type, timing
    #     else:
    #         # For other commands, return module index and result name
    #         module_index = self.module_combo.currentIndex()
    #         result_name = self.result_combo.currentText()
    #         return module_index, result_name, command_type, timing

    def _default_literal(self):
        """Return the map default as a Python literal string, or None.

        A value already parseable as a literal (``10``, ``1.5``, ``'auto'``)
        is emitted verbatim; a bare word is quoted so the assembled command
        round-trips through ``ast.literal_eval``.
        """
        import ast

        text = self.map_default.text().strip()
        if not text:
            return None
        try:
            ast.literal_eval(text)
            return text
        except (ValueError, SyntaxError):
            return repr(text)

    def get_command(self):
        command_type = self.command_combo.currentText()
        timing = "before" if self.timing_before_radio.isChecked() else "start"
        if timing == "before":
            timing_cmd = "$"
        else:
            timing_cmd = "$$"

        if command_type == "map":
            # For map command, return map option instead of module/result
            map_option = self.map_combo.currentText()
            default = self._default_literal()
            if default is None:
                command_string = f"('{timing_cmd}map', '{map_option}')"
            else:
                command_string = (
                    f"('{timing_cmd}map', '{map_option}', {default})"
                )
        elif command_type == "index":
            map_option = self.index_combo.currentText()
            index = self.index_spin.value()
            command_string = f"('{timing_cmd}index {index}', '{map_option}')"
        elif command_type == "Prior Result":
            if self.prior_thisstage.isChecked():
                cmd_prefix = "results"
                workflow_modules = self.workflow_modules
            elif self.prior_singlestage_list.isChecked():
                cmd_prefix = "all_results, single_dataset, $$all"
                workflow_modules = self.parent.single_workflow_modules

            module_index = self.module_combo.currentIndex()
            # Validate index against the active workflow list
            if module_index < 0 or module_index >= len(workflow_modules):
                return "(invalid module selection)"
            module_name = self.module_combo.currentText()
            if ":" not in module_name:
                return "(invalid module selection)"
            module_name = module_name[module_name.index(":") + 2 :]
            result_name = self.result_combo.currentText()

            if self.modify_combo.currentText() == "multiply":
                modify_operator = "*"
            elif self.modify_combo.currentText() == "divide":
                modify_operator = "/"
            elif self.modify_combo.currentText() == "add":
                modify_operator = "+"
            elif self.modify_combo.currentText() == "subtract":
                modify_operator = "-"
            else:
                modify_operator = None
            modify_value = self.modify_value.value()

            if modify_operator is not None:
                mod_str = f" {modify_operator}{modify_value}"
            else:
                mod_str = ""

            command_string = f"('{timing_cmd}get_prior_result{mod_str}', '{cmd_prefix}, {module_index:02d}_{module_name}, {result_name}')"
        elif command_type == "Previous Module Result":
            result_name = self.result_combo.currentText()
            if self.modify_combo.currentText() == "multiply":
                modify_operator = "*"
            elif self.modify_combo.currentText() == "divide":
                modify_operator = "/"
            elif self.modify_combo.currentText() == "add":
                modify_operator = "+"
            elif self.modify_combo.currentText() == "subtract":
                modify_operator = "-"
            else:
                modify_operator = None
            modify_value = self.modify_value.value()
            if modify_operator is not None:
                mod_str = f" {modify_operator}{modify_value}"
            else:
                mod_str = ""

            command_string = f"('{timing_cmd}get_previous_module_result{mod_str}', '{result_name}')"
        elif command_type == "Branch item":
            # $branch_item is resolved by the branch module (per branch),
            # independent of the $ / $$ timing, so it is not prefixed with one.
            key = self.branch_item_key.text().strip()
            if not key:
                command_string = "('$branch_item',)"
            else:
                try:
                    int(key)
                    command_string = f"('$branch_item', {key})"
                except ValueError:
                    command_string = f"('$branch_item', '{key}')"
        return command_string


class TileParametersDialog(QtWidgets.QDialog):
    """Declare and edit per-channel / per-cell tile parameters.

    Per-channel parameters let different channels use different values for a
    single-dataset module parameter (e.g. a per-channel cluster
    ``min_locs``). Declared columns are stored in
    ``window.tree_data["tile_params"]`` and are flattened into the
    ``single_dataset_tileparameters`` dict. Bind a module parameter to a
    column with the parameter row's "cmd" button (map command), which emits
    ``("$$map", <name>, <default>)``.
    """

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.window = window
        self.setWindowTitle("Per-channel parameters")
        self.setModal(True)
        self.resize(500, 440)

        layout = QtWidgets.QVBoxLayout(self)

        intro = QtWidgets.QLabel(
            "Declare parameter columns that vary per channel (broadcast "
            "across datasets) or per dataset x channel cell. Bind a module "
            "parameter to a column with its 'cmd' button (map command). "
            "Blank cells fall back to the column default."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        # Existing columns + removal
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Column:"))
        self.column_combo = QtWidgets.QComboBox()
        self.column_combo.currentTextChanged.connect(self._on_column_selected)
        row.addWidget(self.column_combo, stretch=1)
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.remove_button.clicked.connect(self._remove_column)
        row.addWidget(self.remove_button)
        layout.addLayout(row)

        # Add new column
        add_box = QtWidgets.QGroupBox("Add column")
        add_layout = QtWidgets.QGridLayout(add_box)
        add_layout.addWidget(QtWidgets.QLabel("Name:"), 0, 0)
        self.name_edit = QtWidgets.QLineEdit()
        add_layout.addWidget(self.name_edit, 0, 1, 1, 3)
        add_layout.addWidget(QtWidgets.QLabel("Scope:"), 1, 0)
        self.scope_channel = QtWidgets.QRadioButton("per channel")
        self.scope_cell = QtWidgets.QRadioButton("per cell")
        self.scope_channel.setChecked(True)
        add_layout.addWidget(self.scope_channel, 1, 1)
        add_layout.addWidget(self.scope_cell, 1, 2)
        add_layout.addWidget(QtWidgets.QLabel("Default:"), 2, 0)
        self.default_edit = QtWidgets.QLineEdit()
        self.default_edit.setPlaceholderText("e.g. 10")
        add_layout.addWidget(self.default_edit, 2, 1, 1, 2)
        self.add_button = QtWidgets.QPushButton("Add")
        self.add_button.clicked.connect(self._add_column)
        add_layout.addWidget(self.add_button, 2, 3)
        layout.addWidget(add_box)

        # Value table
        self.table = QtWidgets.QTableWidget()
        self.table.itemChanged.connect(self._on_value_changed)
        layout.addWidget(self.table, stretch=1)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

        self._refresh_columns()

    @staticmethod
    def _coerce(text):
        """Parse a cell entry as a Python literal, else keep it as text."""
        import ast

        text = text.strip()
        if text == "":
            return ""
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text

    def _refresh_columns(self):
        self.column_combo.blockSignals(True)
        self.column_combo.clear()
        names = list(self.window._tile_params())
        self.column_combo.addItems(names)
        self.column_combo.blockSignals(False)
        self.remove_button.setEnabled(bool(names))
        self._rebuild_table(self.column_combo.currentText())

    def _add_column(self):
        name = self.name_edit.text().strip()
        if not name:
            return
        scope = "channel" if self.scope_channel.isChecked() else "cell"
        default = self._coerce(self.default_edit.text())
        try:
            self.window.register_tile_param(name, scope, default)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Invalid column", str(e))
            return
        self.name_edit.clear()
        self.default_edit.clear()
        self._refresh_columns()
        self.column_combo.setCurrentText(name)

    def _remove_column(self):
        name = self.column_combo.currentText()
        if not name:
            return
        self.window.unregister_tile_param(name)
        self._refresh_columns()

    def _on_column_selected(self, name):
        self._rebuild_table(name)

    def _rebuild_table(self, name):
        self.table.blockSignals(True)
        try:
            self.table.clear()
            params = self.window._tile_params()
            channels = self.window.tree_data.get("channels", [])
            datasets = self.window.tree_data.get("datasets", [])
            if not name or name not in params:
                self.table.setRowCount(0)
                self.table.setColumnCount(0)
                return
            if params[name]["scope"] == "channel":
                self.table.setColumnCount(2)
                self.table.setHorizontalHeaderLabels(["channel", name])
                self.table.setRowCount(len(channels))
                for r, ch in enumerate(channels):
                    self._set_key_item(r, 0, ch)
                    self._set_value_item(r, 1, name, channel=ch, dataset=None)
            else:
                self.table.setColumnCount(3)
                self.table.setHorizontalHeaderLabels(
                    ["dataset", "channel", name]
                )
                self.table.setRowCount(len(datasets) * len(channels))
                r = 0
                for ds in datasets:
                    for ch in channels:
                        self._set_key_item(r, 0, ds)
                        self._set_key_item(r, 1, ch)
                        self._set_value_item(
                            r, 2, name, channel=ch, dataset=ds
                        )
                        r += 1
            self.table.resizeColumnsToContents()
        finally:
            self.table.blockSignals(False)

    def _set_key_item(self, row, col, text):
        item = QtWidgets.QTableWidgetItem(text)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(row, col, item)

    def _set_value_item(self, row, col, name, channel, dataset):
        val = self.window.resolve_tile_param(name, dataset, channel)
        item = QtWidgets.QTableWidgetItem("" if val is None else str(val))
        item.setData(Qt.ItemDataRole.UserRole, (channel, dataset))
        self.table.setItem(row, col, item)

    def _on_value_changed(self, item):
        meta = item.data(Qt.ItemDataRole.UserRole)
        if not meta:
            return
        channel, dataset = meta
        name = self.column_combo.currentText()
        if item.text().strip() == "":
            self.window.unset_tile_param_value(name, channel, dataset=dataset)
        else:
            self.window.set_tile_param_value(
                name, self._coerce(item.text()), channel, dataset=dataset
            )


class PhaseSpacePreviewDialog(QtWidgets.QDialog):
    """Preview the simulated origami nlocs/rmsd phase space.

    Simulates the expected ``(nlocs, rmsd)`` cloud for the current
    ``pick_origami`` geometry + kinetics (via
    :func:`picasso_workflow.origami.origami_phase_space_preview`),
    shows it with the suggested pick window, and lets the user write the
    suggested ``min/max_n_locs_per_frame`` (and RMSD) back into the module's
    parameter fields. The simulation is cheap (order 0.1 s), so this is
    interactive.
    """

    def __init__(self, parent, param_values, apply_callback):
        super().__init__(parent)
        self.setWindowTitle("Origami phase-space preview")
        self.resize(760, 680)
        self._params = param_values or {}
        self._apply_callback = apply_callback
        self._preview = None

        layout = QtWidgets.QVBoxLayout(self)

        # Acquisition inputs that are not part of the module parameters
        # (they come from the movie/camera at run time).
        form = QtWidgets.QFormLayout()
        self.n_frames_spin = QtWidgets.QSpinBox()
        self.n_frames_spin.setRange(1, 100_000_000)
        self.n_frames_spin.setValue(40000)
        form.addRow("Number of frames:", self.n_frames_spin)
        self.pixelsize_spin = QtWidgets.QDoubleSpinBox()
        self.pixelsize_spin.setRange(1.0, 100000.0)
        self.pixelsize_spin.setValue(130.0)
        self.pixelsize_spin.setSuffix(" nm")
        form.addRow("Pixel size:", self.pixelsize_spin)

        # Simulation inputs. These used to be pick_origami parameters, but they
        # only shape the *suggested* window - the module takes the resulting
        # min/max_rmsd + min/max_n_locs_per_frame explicitly - so they live
        # here in the (design-time) preview instead.
        self.mean_locs_spin = QtWidgets.QDoubleSpinBox()
        self.mean_locs_spin.setRange(0.0, 1e6)
        self.mean_locs_spin.setDecimals(1)
        self.mean_locs_spin.setValue(20.0)
        self.mean_locs_spin.setToolTip(
            "Mean localizations per docking site (0 = derive from kinetics)"
        )
        form.addRow("Mean locs / site:", self.mean_locs_spin)

        self.missing_sites_spin = QtWidgets.QSpinBox()
        self.missing_sites_spin.setRange(0, 1000)
        self.missing_sites_spin.setValue(2)
        form.addRow("Missing sites allowed:", self.missing_sites_spin)

        self.site_uncertainty_spin = QtWidgets.QDoubleSpinBox()
        self.site_uncertainty_spin.setRange(0.0, 1000.0)
        self.site_uncertainty_spin.setValue(3.0)
        self.site_uncertainty_spin.setSuffix(" nm")
        form.addRow("Site uncertainty:", self.site_uncertainty_spin)

        self.n_sim_spin = QtWidgets.QSpinBox()
        self.n_sim_spin.setRange(1, 1_000_000)
        self.n_sim_spin.setValue(1500)
        form.addRow("# simulations:", self.n_sim_spin)

        self.sim_quantile_spin = QtWidgets.QDoubleSpinBox()
        self.sim_quantile_spin.setRange(0.0, 0.5)
        self.sim_quantile_spin.setDecimals(4)
        self.sim_quantile_spin.setValue(0.01)
        form.addRow("Window tail quantile:", self.sim_quantile_spin)

        self.random_seed_spin = QtWidgets.QSpinBox()
        self.random_seed_spin.setRange(0, 1_000_000_000)
        self.random_seed_spin.setValue(0)
        form.addRow("Random seed:", self.random_seed_spin)

        # kinetics (used only when 'Mean locs / site' is 0); free-text so
        # scientific notation is natural (k_on 1e6, concentration 5e-9, ...)
        self.kinetics_edits = {}
        for key, placeholder in (
            ("k_on", "1e6"),
            ("tau_b", "0.5"),
            ("concentration", "5e-9"),
            ("exposure", "0.1"),
        ):
            edit = QtWidgets.QLineEdit()
            edit.setPlaceholderText(placeholder)
            self.kinetics_edits[key] = edit
            form.addRow(f"kinetics {key}:", edit)
        layout.addLayout(form)

        self.sim_button = QtWidgets.QPushButton("Simulate && preview")
        self.sim_button.clicked.connect(self._simulate)
        layout.addWidget(self.sim_button)

        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        self._figure = Figure(figsize=(6, 4))
        self._canvas = FigureCanvasQTAgg(self._figure)
        layout.addWidget(self._canvas, 1)

        self.result_label = QtWidgets.QLabel(
            "Set the acquisition parameters and click " "'Simulate & preview'."
        )
        self.result_label.setWordWrap(True)
        layout.addWidget(self.result_label)

        buttons = QtWidgets.QDialogButtonBox()
        self.apply_button = buttons.addButton(
            "Apply window to parameters",
            QtWidgets.QDialogButtonBox.ButtonRole.ApplyRole,
        )
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self._apply)
        close_button = buttons.addButton(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        close_button.clicked.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _as_float(value, default):
        try:
            if value is None or value == "":
                return default
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _as_int(value, default):
        try:
            if value is None or value == "":
                return default
            return int(value)
        except (TypeError, ValueError):
            return default

    def _simulate(self):
        from picasso_workflow.outpost.origami import origami

        p = self._params
        geometry = p.get("geometry")
        if not geometry:
            self.result_label.setText(
                "No geometry set - fill in the 'geometry' parameter "
                "(e.g. {'n_rows': 3, 'n_cols': 4, 'spacing_nm': 20}) first."
            )
            return
        mean_locs = self.mean_locs_spin.value() or None
        kinetics = None
        if mean_locs is None:
            vals = {
                k: self._as_float(e.text(), None)
                for k, e in self.kinetics_edits.items()
            }
            if all(v is not None for v in vals.values()):
                kinetics = vals
        if kinetics is None and mean_locs is None:
            self.result_label.setText(
                "Set 'Mean locs / site', or fill all four kinetics fields "
                "(k_on, tau_b, concentration, exposure), to simulate."
            )
            return
        try:
            preview = origami.origami_phase_space_preview(
                geometry,
                n_frames=self.n_frames_spin.value(),
                kinetics=kinetics,
                mean_locs_per_site=mean_locs,
                missing_sites_allowed=self.missing_sites_spin.value(),
                site_uncertainty_nm=self.site_uncertainty_spin.value(),
                pixelsize=self.pixelsize_spin.value(),
                n_sim=self.n_sim_spin.value(),
                sim_quantile=self.sim_quantile_spin.value(),
                random_seed=self.random_seed_spin.value(),
            )
        except Exception as exc:
            self.result_label.setText(f"Simulation failed: {exc}")
            return

        self._preview = preview
        self._plot(preview)
        self.result_label.setText(
            "Suggested window:  min_n_locs_per_frame = "
            f"{preview['min_n_locs_per_frame']:.4g},  "
            f"max_n_locs_per_frame = {preview['max_n_locs_per_frame']:.4g}  "
            f"(RMSD {preview['min_rmsd']:.3g}-{preview['max_rmsd']:.3g} px).  "
            f"{preview['n_sites_expected']} sites, "
            f"{preview['mean_locs_per_site']:.1f} locs/site."
        )
        self.apply_button.setEnabled(True)

    def _plot(self, preview):
        from matplotlib.patches import Rectangle

        self._figure.clear()
        ax = self._figure.add_subplot(111)
        ax.scatter(
            preview["sim_nlocs_per_frame"],
            preview["sim_rmsd_px"],
            s=8,
            alpha=0.3,
            color="b",
            label="expected origami",
        )
        x0 = preview["min_n_locs_per_frame"]
        x1 = preview["max_n_locs_per_frame"]
        y0 = preview["min_rmsd"]
        y1 = preview["max_rmsd"]
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="r",
                lw=2,
                label="pick window",
            )
        )
        ax.set_xlabel("# localizations per frame in footprint")
        ax.set_ylabel("root mean square distance (camera px)")
        ax.legend()
        self._figure.tight_layout()
        self._canvas.draw()

    def _apply(self):
        if not self._preview:
            return
        w = self._preview
        self._apply_callback(
            w["min_n_locs_per_frame"],
            w["max_n_locs_per_frame"],
            w["min_rmsd"],
            w["max_rmsd"],
        )
        self.accept()


class GettingStartedDialog(QtWidgets.QDialog):
    """First-run onboarding: explains where settings live and how to begin.

    Shown automatically on first launch (a fresh install runs on built-in
    default settings, which otherwise leaves a new user with no obvious next
    step). Reopenable from the Help menu.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Getting started with picasso-workflow")
        self.setMinimumWidth(560)
        layout = QtWidgets.QVBoxLayout(self)

        cfg = self.user_config_path()
        text = QtWidgets.QLabel(
            "<h3>Welcome to picasso-workflow</h3>"
            "<p>You're running with built-in <b>default settings</b>. To do "
            "real work you'll want your own configuration.</p>"
            "<p><b>Where settings live.</b> picasso-workflow reads a per-user "
            "config file:<br><code>"
            f"{cfg}</code><br>"
            "Create and edit it to set your workflow <i>templates</i> and "
            "(optionally) Confluence reporting. It overrides the built-in "
            "defaults — you never edit the installed app itself.</p>"
            "<p><b>Good to know.</b> The <b>Doctor</b> tab (top-right) shows "
            "which config and <code>.env</code> files are loaded and from "
            "where, so you can confirm your settings took effect.</p>"
            "<p><b>First steps</b></p>"
            "<ol>"
            "<li>Create your settings file (button below) and edit it.</li>"
            "<li>Pick a <b>Results Folder</b> at the top of the window.</li>"
            "<li>Load a template or build a workflow, then <b>Run</b>.</li>"
            "</ol>"
        )
        text.setTextFormat(Qt.TextFormat.RichText)
        text.setWordWrap(True)
        text.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
        )
        layout.addWidget(text)

        layout.addWidget(self._build_confluence_group())

        btns = QtWidgets.QHBoxLayout()
        create_btn = QtWidgets.QPushButton("Create my settings file…")
        create_btn.clicked.connect(lambda: self.open_user_config(self))
        btns.addWidget(create_btn)
        ssh_btn = QtWidgets.QPushButton("Set up cluster SSH…")
        ssh_btn.setToolTip(
            "Optional: set up key-based SSH to your SLURM login node so you "
            "can run workflows on the cluster (generate a key, test the "
            "connection, install it with ssh-copy-id)."
        )
        ssh_btn.clicked.connect(self._setup_cluster_ssh)
        btns.addWidget(ssh_btn)
        btns.addStretch(1)
        self.dont_show = QtWidgets.QCheckBox("Don't show this again")
        self.dont_show.setChecked(True)
        btns.addWidget(self.dont_show)
        close_btn = QtWidgets.QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        close_btn.setDefault(True)
        btns.addWidget(close_btn)
        layout.addLayout(btns)

    def _setup_cluster_ssh(self):
        """Open the main window's SSH-setup dialog.

        An optional onboarding step; delegates to ``Window.on_configure_ssh``.
        """
        window = self.parent()
        if window is not None and hasattr(window, "on_configure_ssh"):
            window.on_configure_ssh()
        else:  # pragma: no cover - defensive (dialog without the main window)
            QtWidgets.QMessageBox.information(
                self,
                "Set up cluster SSH",
                "Open the main window, then use the Run tab's "
                "'Configure / Test connection…' button to set up SSH to the "
                "cluster.",
            )

    def _build_confluence_group(self):
        """Optional Confluence token entry, persisted to the per-user .env."""
        box = QtWidgets.QGroupBox("Confluence reporting (optional)")
        v = QtWidgets.QVBoxLayout(box)

        info = QtWidgets.QLabel(
            "To publish reports to Confluence, picasso-workflow needs a "
            "personal access token in the <code>CONFLUENCE_TOKEN</code> "
            "environment variable.<br>"
            "<b>Get one:</b> in Confluence, open your profile → "
            "<i>Settings → Personal Access Tokens</i> (Server/Data Center) or "
            "<i>id.atlassian.com → Security → API tokens</i> (Cloud), create a "
            "token, and paste it below.<br>"
            "It is saved to your per-user <code>.env</code> and loaded on every "
            "launch — never written to <code>config.yaml</code> or the logs."
            f"<br>File location: <code>{self.env_path()}</code>"
        )
        info.setTextFormat(Qt.TextFormat.RichText)
        info.setWordWrap(True)
        info.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
        )
        v.addWidget(info)

        row = QtWidgets.QHBoxLayout()
        self._token_edit = QtWidgets.QLineEdit()
        self._token_edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
        self._token_edit.setPlaceholderText("paste your Confluence token")
        row.addWidget(self._token_edit, 1)
        show = QtWidgets.QCheckBox("Show")
        show.toggled.connect(
            lambda on: self._token_edit.setEchoMode(
                QtWidgets.QLineEdit.EchoMode.Normal
                if on
                else QtWidgets.QLineEdit.EchoMode.Password
            )
        )
        row.addWidget(show)
        save = QtWidgets.QPushButton("Save token")
        save.clicked.connect(self._save_token)
        row.addWidget(save)
        v.addLayout(row)

        self._token_status = QtWidgets.QLabel()
        self._refresh_token_status()
        v.addWidget(self._token_status)
        return box

    @staticmethod
    def _token_env_names():
        """The Confluence token env vars, from confluence.py's single source."""
        try:
            from picasso_workflow.confluence import _CONFLUENCE_PROFILES

            return _CONFLUENCE_PROFILES["Confluence"]["token_env"]
        except Exception:  # pragma: no cover - defensive fallback
            return ("CONFLUENCE_TOKEN", "CONFLUENCE_BEARER")

    def _refresh_token_status(self):
        is_set = any(os.environ.get(name) for name in self._token_env_names())
        self._token_status.setText(
            "A Confluence token is currently set."
            if is_set
            else "No Confluence token is set yet."
        )

    def _save_token(self):
        token = self._token_edit.text().strip()
        if not token:
            QtWidgets.QMessageBox.information(
                self, "No token", "Paste a token first, then click Save."
            )
            return
        ok, message = self.save_confluence_token(token)
        if ok:
            self._token_edit.clear()
            self._refresh_token_status()
            QtWidgets.QMessageBox.information(self, "Token saved", message)
        else:
            QtWidgets.QMessageBox.warning(
                self, "Could not save token", message
            )

    @staticmethod
    def _config_dir():
        from picasso_workflow import _user_config_dir

        return _user_config_dir()

    @staticmethod
    def env_path():
        return GettingStartedDialog._config_dir() / ".env"

    @staticmethod
    def _env_template():
        """Starter body for a fresh per-user ``.env``.

        Seeds the variables a typical user needs, grouped and commented out, so
        they can discover and uncomment what they need by editing the file. The
        operational Confluence token line is left live (empty) for
        :meth:`save_confluence_token` to fill in place. The pytest-only
        Confluence target (``TEST_CONFLUENCE_*``) is intentionally omitted --
        it is for the test suite, not day-to-day use.
        """
        canonical = GettingStartedDialog._token_env_names()[0]
        return (
            "# picasso-workflow per-user environment -- auto-loaded at import.\n"
            "# Secrets live here (never in config.yaml or the logs); keep "
            "chmod 600.\n"
            "# Uncomment and set the variables you need; delete the rest.\n"
            "\n"
            "# --- Confluence (operational reporting target) ---\n"
            f"{canonical}=\n"
            "# CONFLUENCE_URL=https://your.site/wiki\n"
            "# CONFLUENCE_SPACE=SPACEKEY\n"
            "# CONFLUENCE_BASE_PAGE=Landing Page\n"
            "# CONFLUENCE_USERNAME=you@example.com\n"
            "\n"
            "# --- picasso-registry (provenance/metrics service) ---\n"
            "# PAINT_REGISTRY_SERVICE_URL=http://host:port\n"
            "# PAINT_REGISTRY_TOKEN=\n"
        )

    @staticmethod
    def save_confluence_token(token):
        """Persist ``token`` as the Confluence token in the per-user .env.

        Writes to ``~/.config/picasso_workflow/.env`` (loaded at every launch),
        tightens its permissions, and sets the variable in the current process
        so it takes effect immediately. A brand-new file is seeded from
        :meth:`_env_template` so the other recognised variables are discoverable
        (commented out). The token value is never logged. Returns
        ``(ok, message)``.
        """
        from dotenv import set_key

        canonical = GettingStartedDialog._token_env_names()[0]
        try:
            env = GettingStartedDialog.env_path()
            env.parent.mkdir(parents=True, exist_ok=True)
            if not env.exists():
                env.write_text(
                    GettingStartedDialog._env_template(), encoding="utf-8"
                )
            try:
                os.chmod(env, 0o600)
            except OSError:
                pass  # best-effort (e.g. Windows)
            set_key(str(env), canonical, token)
            os.environ[canonical] = token  # effective this session
        except Exception as e:
            return False, str(e)
        return True, f"Saved to {env}. It will be used on every launch."

    @staticmethod
    def user_config_path():
        return GettingStartedDialog._config_dir() / "config.yaml"

    @staticmethod
    def marker_path():
        return GettingStartedDialog._config_dir() / ".getting_started_shown"

    @staticmethod
    def open_user_config(parent=None):
        """Seed the per-user config from the bundled template, then open it."""
        cfg = GettingStartedDialog.user_config_path()
        try:
            cfg.parent.mkdir(parents=True, exist_ok=True)
            if not cfg.exists():
                from picasso_workflow import (
                    _bundled_template_path,
                    _comment_out_template_keys,
                    _site_config_data,
                )

                text = _bundled_template_path().read_text(encoding="utf-8")
                # Anything the site-wide (all-users) config already sets is
                # commented out here, so the per-user file -- merged on top --
                # doesn't silently override the admin's settings. Passing the
                # parsed site data (not just its keys) lets a group-wide
                # sub-key (e.g. Confluence.URL) be commented while per-user
                # sub-keys (Space / Username) stay editable.
                text = _comment_out_template_keys(text, _site_config_data())
                cfg.write_text(text, encoding="utf-8")
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(cfg)))
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                parent, "Could not create the settings file", str(e)
            )

    @staticmethod
    def open_site_config(parent=None):
        """Open (creating if needed) the site-wide, all-users config.yaml.

        The site config lives at ``_site_config_path()``
        (``C:\\ProgramData\\picasso_workflow\\config.yaml`` on Windows,
        ``/etc/picasso_workflow/config.yaml`` elsewhere) -- OUTSIDE the install
        folder, so it survives app uninstall/reinstall (version updates). It
        provides shared defaults for every user; per-user config overrides it.

        Writing there usually needs admin rights (ProgramData / /etc), and the
        GUI runs unelevated even for an admin under UAC. So: if the file is
        missing we try to create a fully-commented template there; if that is
        denied, we show the exact path plus an elevated command. Any other
        failure shows a plain error (never a silent crash), and if the file
        can't be opened by an associated editor we at least show its path.
        """
        from picasso_workflow import _bundled_template_path, _site_config_path

        site = _site_config_path()
        try:
            if not site.exists():
                site.parent.mkdir(parents=True, exist_ok=True)
                tmpl = _bundled_template_path().read_text(encoding="utf-8")
                # Comment every active line: a freshly-seeded site file must
                # contribute NOTHING until the admin uncomments real shared
                # values -- otherwise the template's placeholders (blank
                # Confluence URL, clusterXXX, ...) would become the effective
                # config (the per-user file is merged on top, but the site
                # file's presence already suppresses the bundled template).
                body = "\n".join(
                    (
                        ln
                        if (ln.strip() == "" or ln.lstrip().startswith("#"))
                        else "# " + ln
                    )
                    for ln in tmpl.split("\n")
                )
                header = (
                    "# Site-wide (all-users) picasso-workflow configuration.\n"
                    "# Shared defaults for every user on this machine; each\n"
                    "# user's own config.yaml overrides these keys.\n"
                    "#\n"
                    "# This file lives OUTSIDE the install folder, so it\n"
                    "# SURVIVES app updates (uninstall/reinstall). Uncomment\n"
                    "# and set the keys you want to share below.\n\n"
                )
                try:
                    site.write_text(header + body, encoding="utf-8")
                except Exception:
                    # Don't leave a partial/empty file behind: load_config
                    # would load it as the site layer (its mere presence
                    # suppresses the bundled template), silently dropping the
                    # get-started defaults.
                    try:
                        site.unlink()
                    except OSError:
                        pass
                    raise
            if not QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(site))
            ):
                # No associated editor for .yaml (common under ProgramData) --
                # still tell the user where the file is.
                QtWidgets.QMessageBox.information(
                    parent,
                    "Site-wide config",
                    "The site-wide config is at:\n\n"
                    f"{site}\n\n"
                    "Open it in a text editor to set shared defaults.",
                )
        except (PermissionError, OSError) as e:
            if sys.platform == "win32":
                how = (
                    f'New-Item -ItemType Directory -Force "{site.parent}"\n'
                    f'notepad "{site}"'
                )
            else:
                how = f'sudo mkdir -p "{site.parent}"\nsudo nano "{site}"'
            QtWidgets.QMessageBox.information(
                parent,
                "Site-wide config needs administrator rights",
                "The site-wide config lives (and must be created) at:\n\n"
                f"{site}\n\n"
                "Writing there needs administrator rights. Open an elevated "
                "terminal and run:\n\n"
                f"{how}\n\n"
                "It lives outside the install folder, so it survives app "
                f"updates.\n\n({e})",
            )
        except Exception as e:  # never crash the menu action
            QtWidgets.QMessageBox.warning(
                parent,
                "Could not open the site-wide config",
                str(site) + f"\n\n{e}",
            )

    def accept(self):
        if self.dont_show.isChecked():
            try:
                m = self.marker_path()
                m.parent.mkdir(parents=True, exist_ok=True)
                m.write_text("1", encoding="utf-8")
            except Exception:
                pass
        super().accept()


class _SshTestWorker(QtCore.QObject):
    """Run :func:`ssh_setup.test_ssh` off the GUI thread.

    Emits ``finished(verdict)`` where ``verdict`` is an
    :class:`picasso_workflow.ssh_setup.SshVerdict`.
    """

    finished = QtCore.pyqtSignal(object)

    def __init__(self, hostname, username, ssh_key_path):
        super().__init__()
        self._hostname = hostname
        self._username = username
        self._ssh_key_path = ssh_key_path

    def run(self):
        from picasso_workflow import ssh_setup

        try:
            verdict = ssh_setup.test_ssh(
                self._hostname,
                self._username,
                ssh_key_path=self._ssh_key_path,
            )
        except Exception as e:  # pragma: no cover - defensive
            verdict = ssh_setup.SshVerdict(
                False, ssh_setup.CAT_ERROR, f"SSH test failed: {e}"
            )
        self.finished.emit(verdict)


class _SshCallWorker(QtCore.QObject):
    """Run an arbitrary blocking callable off the GUI thread.

    Emits ``finished(ok, payload)`` -- ``(True, return_value)`` on success or
    ``(False, exception)`` on error. Used by ``Window._run_ssh`` to keep the UI
    responsive (and the status-bar activity animating) while a synchronous SLURM
    SSH round-trip runs.
    """

    finished = QtCore.pyqtSignal(bool, object)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def run(self):
        try:
            self.finished.emit(True, self._fn())
        except Exception as e:
            self.finished.emit(False, e)


class SshSetupDialog(QtWidgets.QDialog):
    """Configure and test the SSH link to a SLURM login node.

    A thin PyQt wrapper over :mod:`picasso_workflow.ssh_setup` (all logic lives
    there): detect existing state, probe the connection off-thread ("test
    before save"), guide the one-time ``ssh-copy-id`` step, optionally push the
    Confluence token to the node (reusing the Doctor tab's upload worker), and
    persist the node to the per-user ``config.yaml`` on accept.
    """

    def __init__(
        self,
        parent=None,
        default_username=None,
        default_host=None,
        default_label=None,
    ):
        super().__init__(parent)
        from picasso_workflow import ssh_setup

        self._ssh_setup = ssh_setup
        self.setWindowTitle("Configure SSH connection to SLURM login node")
        self.setMinimumWidth(600)

        self._threads = []
        self._quit_hook_connected = False
        self._tested_ok = False
        # Params of the last successful test (for the token push + persist).
        self._good_hostname = ""
        self._good_username = ""
        self._good_key_path = None
        # (hostname, resolved-username, key) the in-flight probe is testing.
        self._probed = None

        state = ssh_setup.detect_state()
        first_host = ""
        first_username = ""
        if state.hosts:
            first_label = next(iter(state.hosts))
            first_host = state.hosts[first_label]
            first_username = state.usernames.get(first_label, "")

        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "<p>Set up key-based SSH to your SLURM login node. The connection "
            "is <b>tested before it is saved</b>. If your key isn't on the "
            "node yet, the test shows a one-time command to install it — run "
            "that once in a terminal (it asks for your cluster password; this "
            "app never sees it), then test again.</p>"
        )
        intro.setTextFormat(Qt.TextFormat.RichText)
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QtWidgets.QFormLayout()
        layout.addLayout(form)

        self.host_edit = QtWidgets.QLineEdit()
        self.host_edit.setPlaceholderText("e.g., login.cluster.institute.edu")
        self.host_edit.setText(default_host or first_host)
        form.addRow("Login node (hostname):", self.host_edit)

        self.username_edit = QtWidgets.QLineEdit()
        self.username_edit.setText(
            default_username or first_username or "$USER"
        )
        form.addRow("Username:", self.username_edit)

        key_row = QtWidgets.QHBoxLayout()
        self.key_edit = QtWidgets.QLineEdit()
        self.key_edit.setPlaceholderText("private key, e.g. ~/.ssh/id_ed25519")
        if state.key_path:
            self.key_edit.setText(state.key_path)
        key_row.addWidget(self.key_edit, stretch=1)
        browse_btn = QtWidgets.QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_key)
        key_row.addWidget(browse_btn)
        gen_btn = QtWidgets.QPushButton("Generate key")
        gen_btn.clicked.connect(self._generate_key)
        key_row.addWidget(gen_btn)
        key_widget = QtWidgets.QWidget()
        key_widget.setLayout(key_row)
        form.addRow("SSH key:", key_widget)

        self.label_edit = QtWidgets.QLineEdit()
        # Pre-filled with the originating cluster key when opened for an
        # EXISTING cluster (Run tab / submit pre-flight), so saving updates that
        # key's login node instead of creating a spurious new host entry keyed
        # by the hostname. Blank (onboarding) still defaults to the hostname.
        if default_label:
            self.label_edit.setText(default_label)
        self.label_edit.setPlaceholderText(
            "label for this node (defaults to the hostname)"
        )
        self.label_edit.setToolTip(
            "The key under SlurmLoginNodes shown in the Run-tab host "
            "dropdown. Leave blank to use the hostname."
        )
        form.addRow("Label (optional):", self.label_edit)

        # Test + status
        test_row = QtWidgets.QHBoxLayout()
        self.test_button = QtWidgets.QPushButton("Test connection")
        self.test_button.clicked.connect(self._test_connection)
        test_row.addWidget(self.test_button)
        test_row.addStretch(1)
        layout.addLayout(test_row)

        self.status_label = QtWidgets.QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.status_label)

        # ssh-copy-id guidance (revealed on auth / no-key verdicts)
        self.copyid_group = QtWidgets.QGroupBox(
            "Install your public key on the login node"
        )
        copyid_layout = QtWidgets.QVBoxLayout(self.copyid_group)
        copyid_hint = QtWidgets.QLabel(
            "Run this once in a terminal (it will ask for your cluster "
            "password), then press <b>Test connection</b> again:"
        )
        copyid_hint.setTextFormat(Qt.TextFormat.RichText)
        copyid_hint.setWordWrap(True)
        copyid_layout.addWidget(copyid_hint)
        copyid_cmd_row = QtWidgets.QHBoxLayout()
        self.copyid_edit = QtWidgets.QLineEdit()
        self.copyid_edit.setReadOnly(True)
        copyid_cmd_row.addWidget(self.copyid_edit, stretch=1)
        copyid_copy_btn = QtWidgets.QPushButton("Copy")
        copyid_copy_btn.clicked.connect(self._copy_copyid_command)
        copyid_cmd_row.addWidget(copyid_copy_btn)
        copyid_layout.addLayout(copyid_cmd_row)
        self.copyid_group.setVisible(False)
        layout.addWidget(self.copyid_group)

        # Confluence-token push (enabled only after a successful test)
        self.push_token_button = QtWidgets.QPushButton(
            "Push Confluence token to login node"
        )
        self.push_token_button.setToolTip(
            "Copy your locally configured Confluence token to the login node "
            "so cluster jobs can report to Confluence. Enabled after a "
            "successful connection test."
        )
        self.push_token_button.setEnabled(False)
        self.push_token_button.clicked.connect(self._push_token)
        layout.addWidget(self.push_token_button)

        self.push_status_label = QtWidgets.QLabel("")
        self.push_status_label.setWordWrap(True)
        layout.addWidget(self.push_status_label)

        # OK / Cancel (OK only after a successful test)
        self.button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        self.button_box.accepted.connect(self._on_accept)
        self.button_box.rejected.connect(self.reject)
        self._ok_button = self.button_box.button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
        )
        self._ok_button.setEnabled(False)
        layout.addWidget(self.button_box)

        # Any change to the connection parameters invalidates a prior passing
        # test, so OK (and the token push) cannot persist stale host/user/key.
        # Connected last so the initial setText() calls above do not fire it.
        for edit in (self.host_edit, self.username_edit, self.key_edit):
            edit.textChanged.connect(self._invalidate_test)

    # -- fields ------------------------------------------------------------
    def _invalidate_test(self, *args):
        self.copyid_group.setVisible(False)
        if not self._tested_ok:
            return
        self._tested_ok = False
        self._ok_button.setEnabled(False)
        self.push_token_button.setEnabled(False)
        self._set_status(
            "Settings changed — test the connection again.", ok=None
        )

    def _current_label(self):
        label = self.label_edit.text().strip()
        return label or self.host_edit.text().strip()

    def _browse_key(self):
        start = self.key_edit.text().strip() or os.path.join(
            os.path.expanduser("~"), ".ssh"
        )
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select SSH private key", start
        )
        if path:
            self.key_edit.setText(path)

    def _generate_key(self):
        path = self.key_edit.text().strip() or None
        QtWidgets.QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            new_path = self._ssh_setup.generate_ssh_key(key_path=path)
        except FileExistsError as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            existing = str(e)
            reply = QtWidgets.QMessageBox.question(
                self,
                "Key already exists",
                f"A key already exists at:\n{existing}\n\nUse this existing "
                "key?",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
            )
            if reply == QtWidgets.QMessageBox.StandardButton.Yes:
                self.key_edit.setText(existing)
            return
        except Exception as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(
                self, "Could not generate key", str(e)
            )
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self.key_edit.setText(new_path)
        QtWidgets.QMessageBox.information(
            self,
            "SSH key generated",
            f"Created a new SSH key at:\n{new_path}\n\nInstall it on the "
            "login node (Test connection, then the ssh-copy-id step).",
        )

    def _copy_copyid_command(self):
        QtWidgets.QApplication.clipboard().setText(self.copyid_edit.text())

    # -- connection test (off-thread) --------------------------------------
    def _current_params(self):
        """(hostname, resolved-username, key) from the live fields."""
        return (
            self.host_edit.text().strip(),
            self._ssh_setup.resolve_username(self.username_edit.text()),
            self.key_edit.text().strip() or None,
        )

    def _test_connection(self):
        hostname, username, key_path = self._current_params()
        if not hostname or not username:
            self._set_status(
                "A host and a username are both required.", ok=False
            )
            return
        # Capture exactly what we probe (with $USER expanded), so the saved
        # values are the tested ones -- not whatever the fields hold when the
        # async result returns.
        self._probed = (hostname, username, key_path)
        # New test invalidates the previous good state.
        self._tested_ok = False
        self._ok_button.setEnabled(False)
        self.push_token_button.setEnabled(False)
        self.test_button.setEnabled(False)
        self._set_status("Testing connection…", ok=None)
        worker = _SshTestWorker(hostname, username, key_path)
        self._start_worker(worker, self._on_test_result)

    def _on_test_result(self, verdict):
        self.test_button.setEnabled(True)
        # If the user edited a connection field while the probe was in flight,
        # the verdict is for stale params -- require a fresh test.
        if self._current_params() != self._probed:
            self.copyid_group.setVisible(False)
            self._set_status(
                "Settings changed — test the connection again.", ok=None
            )
            return
        hostname, username, key_path = self._probed
        self._set_status(verdict.message, ok=verdict.ok)
        cats = self._ssh_setup
        if verdict.category in (cats.CAT_AUTH, cats.CAT_NO_KEY):
            cmd = cats.install_key_command(
                hostname, username, key_path=key_path
            )
            self.copyid_edit.setText(cmd)
            self.copyid_group.setVisible(True)
        else:
            self.copyid_group.setVisible(False)
        if verdict.ok:
            self._tested_ok = True
            self._good_hostname = hostname
            self._good_username = username
            self._good_key_path = key_path
            self._ok_button.setEnabled(True)
            self.push_token_button.setEnabled(True)

    def _set_status(self, message, ok):
        if ok is True:
            color = "#2e7d32"
        elif ok is False:
            color = "#c62828"
        else:
            color = ""
        self.status_label.setText(message)
        self.status_label.setStyleSheet(f"color: {color};" if color else "")

    # -- Confluence-token push (reuses the Doctor tab's worker) ------------
    def _push_token(self):
        from picasso_workflow.doctor_tab import (
            _ClusterSecretsUploadWorker,
            _local_tokens,
        )

        op, test = _local_tokens()
        if not op and not test:
            QtWidgets.QMessageBox.information(
                self,
                "No Confluence token configured",
                "No Confluence token is set locally, so there is nothing to "
                "push. Set one first via Getting Started or the Doctor tab's "
                "token step, then retry.",
            )
            return
        comm = SlurmCommunicator(
            self._good_hostname,
            self._good_username,
            port=22,
            ssh_key_path=self._good_key_path,
        )
        self.push_token_button.setEnabled(False)
        self.push_status_label.setText("Pushing token to the login node…")
        self.push_status_label.setStyleSheet("")
        worker = _ClusterSecretsUploadWorker(comm, op or "", test or "")
        self._start_worker(worker, self._on_push_result)

    def _on_push_result(self, ok, message):
        self.push_token_button.setEnabled(True)
        color = "#2e7d32" if ok else "#c62828"
        self.push_status_label.setText(message)
        self.push_status_label.setStyleSheet(f"color: {color};")

    # -- accept / persist --------------------------------------------------
    def _on_accept(self):
        if not self._tested_ok:
            return
        label = self._current_label()
        try:
            path = self._ssh_setup.persist_cluster_ssh(
                label, self._good_hostname, self._good_username
            )
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self, "Could not save settings", str(e)
            )
            return
        self.saved_label = label
        self.saved_hostname = self._good_hostname
        self.saved_username = self._good_username
        QtWidgets.QMessageBox.information(
            self,
            "SSH connection saved",
            f"Saved login node '{label}' ({self._good_hostname}) to:\n{path}",
        )
        self.accept()

    # -- worker lifecycle (mirrors doctor_tab._start_cluster_worker) -------
    def _start_worker(self, worker, on_done):
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread._pw_worker = worker
        thread.started.connect(worker.run)
        worker.finished.connect(on_done)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda t=thread: self._forget_thread(t))
        self._threads.append(thread)
        self._connect_quit_hook()
        thread.start()

    def _forget_thread(self, thread):
        if thread in self._threads:
            self._threads.remove(thread)

    def _connect_quit_hook(self):
        if self._quit_hook_connected:
            return
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._stop_threads)
            self._quit_hook_connected = True

    def _stop_threads(self):
        for thread in list(self._threads):
            thread.quit()
            thread.wait()
        self._threads.clear()

    def done(self, result):
        # Unlike the persistent Doctor tab, this dialog is short-lived: stop
        # and join any in-flight worker (e.g. a token upload) before it is
        # destroyed, or Qt tears down a running QThread and aborts the process.
        self._stop_threads()
        super().done(result)


class _UpdateCheckWorker(QtCore.QObject):
    """Runs the GitHub "is there a newer release?" check off the GUI thread."""

    # Emits an update_check.UpdateInfo if a newer release exists, else None.
    finished = QtCore.pyqtSignal(object)

    def __init__(self, current_version: str) -> None:
        super().__init__()
        self._current_version = current_version

    def run(self) -> None:
        try:
            from picasso_workflow.update_check import check_for_update

            result = check_for_update(self._current_version)
        except Exception:  # pragma: no cover - defensive; must never raise
            result = None
        self.finished.emit(result)


class _ReleaseCheckWorker(QtCore.QObject):
    """On-demand GitHub release check (Help -> Check for updates).

    Like :class:`_UpdateCheckWorker` but emits the richer ``CheckResult`` so
    the menu dialog can report up-to-date vs. couldn't-check, not just "newer".
    """

    finished = QtCore.pyqtSignal(object)  # emits update_check.CheckResult

    def __init__(self, current_version: str) -> None:
        super().__init__()
        self._current_version = current_version

    def run(self) -> None:
        from picasso_workflow.update_check import fetch_latest_release

        # fetch_latest_release never raises (it reports status="error").
        self.finished.emit(fetch_latest_release(self._current_version))


class _SelfUpdateWorker(QtCore.QObject):
    """Resolve the latest release's wheel URL (network), off the UI thread.

    Emits ``finished(ok, payload)``: ``payload`` is the wheel URL on success or
    an error message on failure. The detached updater is launched by the GUI
    only *after* the user confirms closing (so declining doesn't leave an armed
    waiter) -- see :func:`self_update.spawn_detached_updater`.
    """

    finished = QtCore.pyqtSignal(bool, str)

    def run(self) -> None:
        try:
            from picasso_workflow import self_update
            from picasso_workflow.update_check import (
                fetch_latest_release_json,
            )

            release = fetch_latest_release_json(timeout=15)
            version = str((release or {}).get("tag_name") or "").lstrip("v")
            url = self_update.wheel_asset_url(
                release or {}, version=version or None
            )
            if url:
                ok, payload = True, url
            else:
                ok, payload = (
                    False,
                    "No update wheel was found in the latest release.",
                )
        except Exception as e:  # pragma: no cover - defensive; must not raise
            ok, payload = False, f"Update failed: {e}"
        self.finished.emit(ok, payload)


class _ClusterImageListWorker(QtCore.QObject):
    """List a shared folder's ``.sif`` images over SSH, off the GUI thread.

    The listing is a blocking SSH round-trip, so it must not run on the GUI
    thread (it would freeze the window, sometimes for seconds behind a VPN).
    Emits ``finished(images, error, image_dir, host, auto)``: ``images`` is the
    sorted list of ``.sif`` basenames (possibly empty) on success, or ``None``
    when the listing failed -- in which case ``error`` is a short
    human-readable message. The ``image_dir``/``host``/``auto`` context is
    echoed back so the GUI-thread handler can be a plain bound method; a
    lambda carrying that context would be a context-less functor connection
    that Qt runs in THIS worker thread (mutating widgets off the GUI thread).
    Never raises into the thread (a dead listing must not abort the process);
    failures travel back as ``error``.
    """

    finished = QtCore.pyqtSignal(object, object, object, object, object)

    def __init__(self, communicator, image_dir, host, auto) -> None:
        super().__init__()
        self._comm = communicator
        self._image_dir = image_dir
        self._host = host
        self._auto = auto

    def _emit(self, images, error) -> None:
        self.finished.emit(
            images, error, self._image_dir, self._host, self._auto
        )

    def run(self) -> None:
        try:
            result = self._comm.execute_ssh_command(
                f"ls -1 {shlex.quote(self._image_dir)}"
            )
        except Exception as exc:  # noqa: BLE001 - reported to the GUI thread
            self._emit(None, str(exc))
            return
        if not result.get("success"):
            self._emit(
                None,
                f"exit {result.get('return_code')}: "
                f"{(result.get('stderr', '') or '').strip()}",
            )
            return
        images = sorted(
            name.strip()
            for name in (result.get("stdout", "") or "").splitlines()
            if name.strip().endswith(".sif")
        )
        self._emit(images, None)


class Window(QtWidgets.QMainWindow):
    """Main window for the picasso-workflow GUI application."""

    def __init__(self):
        from picasso_workflow.metaworkflow import PathParser

        super().__init__()
        self.pathparser = PathParser()
        self.module_descriptor = ModuleDescriptor()

        self.setWindowTitle(f"picasso-workflow {__GUIVERSION__}")
        # Fit small / remote-desktop screens: the tab contents scroll (see
        # _scroll_wrap), so the window may shrink well below them; and it never
        # opens larger than the available screen (e.g. a 13" laptop over RDP).
        self.setMinimumSize(560, 360)
        target_w, target_h = 1024, 640
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(target_w, max(560, avail.width() - 40))
            target_h = min(target_h, max(360, avail.height() - 80))
        self.resize(target_w, target_h)

        self.single_workflow = []
        self.aggregation_workflow = []
        self.single_workflow_modules = []  # List of module name strings
        self.aggregation_workflow_modules = []  # List of module name strings
        self.parameter_widgets = (
            {}
        )  # Dict[param_name, (QLineEdit, param_metadata)]

        # Track currently editing workflow item for auto-save
        self.editing_workflow_index = (
            -1
        )  # -1 means not editing an existing item
        self.editing_workflow_tab = -1  # 0 = single, 1 = aggregation
        # True while a module's parameter form is being populated, so the
        # programmatic value-setting does not trigger the compose-time auto-add.
        self._loading_parameters = False
        # When editing a branch sub-module, this holds
        # {"section": "branch"|"join", "sub": int}; None for a top-level module.
        self.editing_workflow_subnode = None
        # Branch context while editing a branch sub-module:
        # {"n_branches": int, "labels": list|None, "branch_id": int}. None
        # otherwise. _branch_override_params maps a parameter name to its full
        # per-branch value list for the sub-module currently shown, so edits
        # to the displayed branch id write back into ("$branch", [...]).
        self.editing_branch_context = None
        self._branch_override_params = {}

        layout = QtWidgets.QGridLayout()
        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        central_widget.setLayout(layout)

        workflow_template_combo = QtWidgets.QComboBox()
        workflow_template_combo.addItem("")
        # Tolerate a missing / null / non-dict "Templates" in a user-edited
        # config.yaml (same defensiveness as _refresh_template_combo).
        for template in (CONFIG.get("Templates") or {}).keys():
            workflow_template_combo.addItem(template)
        workflow_template_combo.setEditable(False)
        # textActivated (not currentTextChanged): fire on every user pick --
        # including re-selecting the item already shown. currentTextChanged
        # only fires when the text changes, so after loading a template, then
        # a results folder (combo still shows that template), clicking the
        # same template again to reload it was a silent no-op. textActivated
        # also never fires on programmatic repopulation (_refresh_template_combo
        # restoring the selection), so refreshes don't auto-load a template.
        workflow_template_combo.textActivated.connect(self.on_template_changed)
        workflow_template_combo.setToolTip("Load a template workflow")
        layout.addWidget(workflow_template_combo, 0, 0)
        # kept as an attribute so it can be repopulated after a live config
        # reload (Getting Started dialog / Help -> Reload settings).
        self.workflow_template_combo = workflow_template_combo
        # Results folder selection
        results_folder_button = QtWidgets.QPushButton("Results Folder")
        results_folder_button.setToolTip(
            "The folder must be accessible both from this and the compute machine (cluster)."
        )
        # self.files_box.addWidget(results_folder_button, 2, 0)
        layout.addWidget(results_folder_button, 0, 1)
        results_folder_button.clicked.connect(self.select_results_folder)
        self.results_folder_display = DroppableFolderLineEdit()
        self.results_folder_display.setReadOnly(False)
        self.results_folder_display.setPlaceholderText(
            "No folder selected (drag & drop a folder here)"
        )
        self.results_folder_display.textChanged.connect(
            self.set_results_folder_display
        )
        self.results_folder_display.folderDropped.connect(
            self.on_results_folder_dropped
        )
        # self.files_box.addWidget(self.results_folder_display, 2, 1, 1, 2)
        layout.addWidget(self.results_folder_display, 0, 2, 1, 2)
        # Investigation type
        self.workflow_type = QtWidgets.QComboBox()
        self.workflow_type.addItem("Single Workflow")
        self.workflow_type.addItem("Aggregation Workflow")
        self.workflow_type.addItem("Investigation Workflow")
        # disable Investigation workflow, which is in Development
        index = self.workflow_type.model().index(2, 0)
        self.workflow_type.model().setData(
            index, 0, Qt.ItemDataRole.UserRole - 1
        )  # 0 disables the item
        self.workflow_type.setItemDelegate(ToolTipDelegate(self.workflow_type))
        self.workflow_type.model().setData(
            index, "Not Implemented yet", Qt.ItemDataRole.ToolTipRole
        )  # Tooltip

        self.workflow_type.currentIndexChanged.connect(
            self._on_workflow_type_changed
        )
        layout.addWidget(self.workflow_type, 0, 4)

        # Update-available banner (hidden until the background check finds a
        # newer release). Sits between the top controls and the tabs; takes no
        # space while hidden.
        self.update_banner = self._build_update_banner()
        layout.addWidget(self.update_banner, 1, 0, 1, 5)

        # Create tab widget
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs, 2, 0, 1, 5)

        # Workflow Config tab
        config_tab = QtWidgets.QWidget()
        config_layout = QtWidgets.QGridLayout(config_tab)
        self.tabs.addTab(self._scroll_wrap(config_tab), "Workflow Config")

        # Files and modules boxes in config tab, separated by a draggable
        # vertical divider so the user can trade width between the two panels.
        self._files_box = QtWidgets.QGroupBox("Files")
        self.files_box = QtWidgets.QGridLayout(self._files_box)
        self._modules_box = QtWidgets.QGroupBox("Modules")
        self.modules_box = QtWidgets.QGridLayout(self._modules_box)
        self.files_modules_splitter = QtWidgets.QSplitter(
            Qt.Orientation.Horizontal
        )
        self.files_modules_splitter.addWidget(self._files_box)
        self.files_modules_splitter.addWidget(self._modules_box)
        self.files_modules_splitter.setChildrenCollapsible(False)
        self.files_modules_splitter.setStretchFactor(0, 1)
        self.files_modules_splitter.setStretchFactor(1, 1)
        # Let the Files panel be dragged narrower than its content's natural
        # width (long file paths elide / the table scrolls) instead of being
        # pinned to the widest file path. SetNoConstraint stops the grid
        # layout from re-imposing the content width as the box minimum.
        self.files_box.setSizeConstraint(
            QtWidgets.QLayout.SizeConstraint.SetNoConstraint
        )
        self._files_box.setMinimumWidth(150)
        config_layout.addWidget(self.files_modules_splitter, 0, 0, 1, 4)

        # Documentation Config tab
        docconfig_tab = QtWidgets.QWidget()
        docconfig_layout = QtWidgets.QGridLayout(docconfig_tab)
        self.tabs.addTab(
            self._scroll_wrap(docconfig_tab), "Documentation Config"
        )

        # Documentation backend toggles
        self.document_confluence_checkbox = QtWidgets.QCheckBox(
            "Document to Confluence"
        )
        self.document_confluence_checkbox.setChecked(True)
        self.document_confluence_checkbox.setToolTip(
            "Upload the analysis report to Confluence. Uncheck to skip "
            "Confluence entirely (no credentials or connection needed)."
        )
        docconfig_layout.addWidget(
            self.document_confluence_checkbox, 0, 0, 1, 2
        )

        self.document_html_checkbox = QtWidgets.QCheckBox(
            "Generate local HTML report"
        )
        self.document_html_checkbox.setChecked(False)
        self.document_html_checkbox.setToolTip(
            "Write a navigable report.html (plus assets) into each run's "
            "result folder. Enabled automatically when Confluence is off."
        )
        docconfig_layout.addWidget(self.document_html_checkbox, 1, 0, 1, 2)

        # Confluence configuration group
        confluence_group = QtWidgets.QGroupBox("Confluence Settings")
        confluence_layout = QtWidgets.QGridLayout(confluence_group)
        docconfig_layout.addWidget(confluence_group, 2, 0, 1, 2)
        # grey out the Confluence fields when Confluence documentation is off
        self.document_confluence_checkbox.toggled.connect(
            confluence_group.setEnabled
        )

        # Get Confluence config with safe defaults
        confluence_config = CONFIG.get("Confluence", {})

        # Confluence URL
        confluence_layout.addWidget(QtWidgets.QLabel("URL:"), 0, 0)
        self.confluence_url_edit = QtWidgets.QLineEdit()
        self.confluence_url_edit.setPlaceholderText(
            "e.g., https://confluence.example.com"
        )
        self.confluence_url_edit.setToolTip(
            "If empty, host will load from environment variable"
        )
        self.confluence_url_edit.setText(confluence_config.get("URL", ""))
        confluence_layout.addWidget(self.confluence_url_edit, 0, 1)

        # Confluence Username
        confluence_layout.addWidget(QtWidgets.QLabel("Username:"), 1, 0)
        self.confluence_username_edit = QtWidgets.QLineEdit()
        self.confluence_username_edit.setPlaceholderText(
            "The email of your confluence acccount"
        )
        self.confluence_username_edit.setToolTip(
            "If empty, host will load from environment variable"
        )
        self.confluence_username_edit.setText(
            confluence_config.get("Username", "")
        )
        confluence_layout.addWidget(self.confluence_username_edit, 1, 1)

        # Confluence Space
        confluence_layout.addWidget(QtWidgets.QLabel("Space:"), 2, 0)
        self.confluence_space_edit = QtWidgets.QLineEdit()
        self.confluence_space_edit.setPlaceholderText(
            "e.g., ~username or TEAM"
        )
        self.confluence_space_edit.setToolTip(
            "If empty, host will load from environment variable"
        )
        self.confluence_space_edit.setText(confluence_config.get("Space", ""))
        confluence_layout.addWidget(self.confluence_space_edit, 2, 1)

        # Confluence Token: deliberately NOT an input field. The token is a
        # secret and is read only from the CONFLUENCE_TOKEN environment
        # variable at run time, so it is never typed into the GUI nor written
        # into the generated start_workflow.py.
        token_note = QtWidgets.QLabel(
            "Token: read from the CONFLUENCE_TOKEN environment variable "
            "(never stored in config or scripts)."
        )
        token_note.setWordWrap(True)
        token_note.setStyleSheet("color: #666;")
        confluence_layout.addWidget(token_note, 3, 0, 1, 2)

        # Parent Page
        confluence_layout.addWidget(QtWidgets.QLabel("Parent Page:"), 4, 0)
        self.confluence_parent_page_edit = QtWidgets.QLineEdit()
        self.confluence_parent_page_edit.setToolTip(
            "If empty, host will load from environment variable"
        )
        self.confluence_parent_page_edit.setPlaceholderText(
            "Page title to create reports under"
        )
        self.confluence_parent_page_edit.setText(
            confluence_config.get("DefaultPage", "")
        )
        confluence_layout.addWidget(self.confluence_parent_page_edit, 4, 1)

        # Add stretch to push widgets to the top
        docconfig_layout.setRowStretch(3, 1)

        # Run tab
        run_tab = QtWidgets.QWidget()
        run_layout = QtWidgets.QGridLayout(run_tab)
        self.tabs.addTab(run_tab, "Run")

        # run configuration
        self.run_tabs = QtWidgets.QTabWidget()
        run_layout.addWidget(self.run_tabs, 2, 0, 1, 4)

        run_on_cluster_tab = QtWidgets.QWidget()
        run_on_cluster_layout = QtWidgets.QVBoxLayout(run_on_cluster_tab)
        self.run_tabs.addTab(
            self._scroll_wrap(run_on_cluster_tab), "Run on SLURM Cluster"
        )

        # Cluster configuration grid -- a grid (not a single HBox row) so the
        # many controls keep usable width. Field columns (1/3/5) stretch; the
        # label columns (0/2/4) stay compact.
        cluster_config_layout = QtWidgets.QGridLayout()
        cluster_config_widget = QtWidgets.QWidget()
        cluster_config_widget.setLayout(cluster_config_layout)
        run_on_cluster_layout.addWidget(cluster_config_widget)
        for _col in (1, 3, 5):
            cluster_config_layout.setColumnStretch(_col, 1)

        # Cluster Host dropdown (row 0, full width)
        cluster_config_layout.addWidget(
            QtWidgets.QLabel("Cluster Host:"), 0, 0
        )
        self.cluster_host_combo = QtWidgets.QComboBox()
        for host in CONFIG.get("SlurmLoginNodes", {}).keys():
            self.cluster_host_combo.addItem(host)
        self.cluster_host_combo.setEditable(True)
        cluster_config_layout.addWidget(self.cluster_host_combo, 0, 1, 1, 5)

        # Resources (row 1): nodes / cores / GPUs
        cluster_config_layout.addWidget(QtWidgets.QLabel("#nodes:"), 1, 0)
        self.cluster_nodes_spin = QtWidgets.QSpinBox()
        self.cluster_nodes_spin.setMinimum(1)
        self.cluster_nodes_spin.setMaximum(1000)
        self.cluster_nodes_spin.setValue(
            CONFIG.get("SlurmDefault", {}).get("nodes", 1)
        )
        cluster_config_layout.addWidget(self.cluster_nodes_spin, 1, 1)

        cluster_config_layout.addWidget(QtWidgets.QLabel("#cores/node:"), 1, 2)
        self.cluster_cores_spin = QtWidgets.QSpinBox()
        self.cluster_cores_spin.setMinimum(1)
        self.cluster_cores_spin.setMaximum(256)
        self.cluster_cores_spin.setValue(
            CONFIG.get("SlurmDefault", {}).get("cores", 1)
        )
        cluster_config_layout.addWidget(self.cluster_cores_spin, 1, 3)

        cluster_config_layout.addWidget(QtWidgets.QLabel("#GPUs/node:"), 1, 4)
        self.cluster_gpus_spin = QtWidgets.QSpinBox()
        self.cluster_gpus_spin.setMinimum(0)
        self.cluster_gpus_spin.setMaximum(64)
        self.cluster_gpus_spin.setValue(
            CONFIG.get("SlurmDefault", {}).get("gpus", 0)
        )
        self.cluster_gpus_spin.setToolTip(
            "Number of GPUs to request per node via SLURM "
            "(adds '#SBATCH --gres=gpu:N'). 0 = no GPU."
        )
        cluster_config_layout.addWidget(self.cluster_gpus_spin, 1, 5)

        # SLURM partition (queue). GPU nodes usually live in a dedicated
        # partition, so a --gres=gpu request must target it or the job never
        # schedules. Populated per selected cluster from config
        # (SlurmPartitions) and editable, so an unlisted partition can be
        # typed by hand. Blank -> omit --partition and use SLURM's default.
        # Scheduling (row 2): partition / memory / timeout
        cluster_config_layout.addWidget(QtWidgets.QLabel("Partition:"), 2, 0)
        self.cluster_partition_combo = QtWidgets.QComboBox()
        self.cluster_partition_combo.setEditable(True)
        self.cluster_partition_combo.setToolTip(
            "SLURM partition to submit to (adds '#SBATCH --partition=...'). "
            "GPU nodes usually require a dedicated partition; leave blank to "
            "use the cluster default partition."
        )
        cluster_config_layout.addWidget(self.cluster_partition_combo, 2, 1)
        self._populate_cluster_partitions(
            str(self.cluster_host_combo.currentText())
        )
        # Repopulate when the cluster changes (each cluster has its own
        # partitions).
        self.cluster_host_combo.currentTextChanged.connect(
            self._populate_cluster_partitions
        )

        # Environment modules to `module load` in the job (space-separated).
        # Prefilled per cluster from config (ClusterEnvironment.<host>.Modules)
        # and editable. GPU fitting needs a CUDA toolkit providing libNVVM, so
        # a cuda module is loaded here (also sets CUDA_HOME for numba). Blank
        # -> load nothing.
        cluster_config_layout.addWidget(QtWidgets.QLabel("Modules:"), 3, 0)
        self.cluster_modules_edit = QtWidgets.QLineEdit()
        self.cluster_modules_edit.setPlaceholderText("e.g., cuda/13.0")
        self.cluster_modules_edit.setToolTip(
            "Environment modules to `module load` in the SLURM job, "
            "space-separated (e.g. 'cuda/13.0'). Required for GPU fitting "
            "(provides libNVVM / CUDA_HOME). Leave blank to load nothing."
        )
        # Tracks the last programmatically applied default, so a manual edit is
        # preserved across cluster changes while an untouched field follows the
        # new cluster's config.
        self._cluster_modules_default = ""
        cluster_config_layout.addWidget(self.cluster_modules_edit, 3, 1, 1, 5)
        self._populate_cluster_modules(
            str(self.cluster_host_combo.currentText())
        )
        self.cluster_host_combo.currentTextChanged.connect(
            self._populate_cluster_modules
        )

        # Apptainer image on the shared mount. The GUI's cluster path always
        # runs the workflow INSIDE this image, so the cluster runs the same
        # picasso-workflow version the image was built with (rather than the
        # host conda env). Editable; defaults to picasso-workflow-<GUI
        # version>.sif. "List" fills the dropdown from the shared folder
        # (config ClusterApptainer.image_dir) over SSH.
        cluster_config_layout.addWidget(
            QtWidgets.QLabel("Apptainer image:"), 4, 0
        )
        self.cluster_image_combo = QtWidgets.QComboBox()
        self.cluster_image_combo.setEditable(True)
        self.cluster_image_combo.setMinimumWidth(240)
        cluster_config_layout.addWidget(self.cluster_image_combo, 4, 1, 1, 4)
        self.cluster_image_refresh_button = QtWidgets.QPushButton("List")
        self.cluster_image_refresh_button.setToolTip(
            "List the .sif images in the shared folder on the selected "
            "cluster (over SSH) and fill the dropdown. The default is "
            "picasso-workflow-<this GUI's version>.sif."
        )
        self.cluster_image_refresh_button.clicked.connect(
            lambda: self._refresh_cluster_images(auto=False)
        )
        cluster_config_layout.addWidget(
            self.cluster_image_refresh_button, 4, 5
        )
        # Version-derived default image name (host-independent); computed once
        # since the installed version cannot change at runtime. Prefer the
        # installed dist metadata (present even in a non-git wheel install,
        # where _version.py / __GUIVERSION__ is "unknown") over __GUIVERSION__.
        self._image_version_default = (
            default_image_basename(resolve_pw_version()) or ""
        )
        # Tracks the last programmatically applied image, so a manual pick is
        # preserved across cluster switches while an untouched field follows
        # the version default (mirrors self._cluster_modules_default).
        self._cluster_image_default = ""
        self._populate_cluster_images(
            str(self.cluster_host_combo.currentText())
        )
        self.cluster_host_combo.currentTextChanged.connect(
            self._populate_cluster_images
        )

        # Memory (row 2, col 2-3)
        cluster_config_layout.addWidget(QtWidgets.QLabel("Memory:"), 2, 2)
        self.cluster_memory_edit = QtWidgets.QLineEdit()
        self.cluster_memory_edit.setPlaceholderText("e.g., 4GB")
        self.cluster_memory_edit.setText(
            CONFIG.get("SlurmDefault", {}).get("memory", "4GB")
        )
        cluster_config_layout.addWidget(self.cluster_memory_edit, 2, 3)

        # Timeout (row 2, col 4-5)
        cluster_config_layout.addWidget(QtWidgets.QLabel("Timeout:"), 2, 4)
        self.cluster_timeout_edit = QtWidgets.QLineEdit()
        self.cluster_timeout_edit.setPlaceholderText("e.g., 24:00:00")
        self.cluster_timeout_edit.setText(
            CONFIG.get("SlurmDefault", {}).get("timeout", "24:00:00")
        )
        cluster_config_layout.addWidget(self.cluster_timeout_edit, 2, 5)

        # Faulthandler: dump the Python->C traceback on a native crash (a
        # LAPACK/CUDA fault in a fit/CRLB call leaves no Python exception).
        # On by default -- negligible overhead, and it turns a silent segfault
        # into a pinpointed frame.
        self.cluster_faulthandler_check = QtWidgets.QCheckBox("faulthandler")
        self.cluster_faulthandler_check.setChecked(True)
        self.cluster_faulthandler_check.setToolTip(
            "Export PYTHONFAULTHANDLER=1 so a native crash (e.g. a LAPACK or "
            "CUDA fault in a fit/CRLB call) prints a Python->C traceback in "
            "the error log instead of dying silently. Inherited by "
            "multiprocessing workers. Negligible overhead; recommended on."
        )
        cluster_config_layout.addWidget(
            self.cluster_faulthandler_check, 5, 0, 1, 2
        )

        # Debug: hide every GPU (CUDA_VISIBLE_DEVICES="") so the fit/CRLB run
        # on the CPU kernels. Off by default; use it to bisect a GPU-side crash
        # from the CPU path (picasso runs the spline CRLB on the GPU whenever
        # one is visible, even for the CPU 'spline-mle' fit method).
        self.cluster_cpu_only_check = QtWidgets.QCheckBox("debug: CPU-only")
        self.cluster_cpu_only_check.setChecked(False)
        self.cluster_cpu_only_check.setToolTip(
            'Export CUDA_VISIBLE_DEVICES="" to hide all GPUs, forcing '
            "picasso's CPU fit/CRLB kernels. Debug switch to isolate a "
            "GPU-side crash (a spline CRLB kernel fault dies as a hard "
            "SIGSEGV, not a catchable error). Leave off for normal / GPU runs."
        )
        cluster_config_layout.addWidget(
            self.cluster_cpu_only_check, 5, 2, 1, 2
        )

        # Estimate memory / #nodes / #GPUs from the loaded workflow + its input
        # localization files and prefill the fields (works on any established
        # workflow, e.g. after changing inputs -- not just the wizard).
        self.cluster_suggest_button = QtWidgets.QPushButton(
            "Suggest resources"
        )
        self.cluster_suggest_button.setToolTip(
            "Estimate memory, #nodes and #GPUs from the current workflow "
            "modules and input localization files, and prefill them. Never "
            "below your config defaults; you can still raise any value."
        )
        self.cluster_suggest_button.clicked.connect(
            self._suggest_cluster_resources
        )
        cluster_config_layout.addWidget(
            self.cluster_suggest_button, 5, 4, 1, 2
        )

        # self.cluster_use_module = QtWidgets.QCheckBox("Use p-w module")
        # self.cluster_use_module.setMaximumWidth(200)
        # self.cluster_use_module.setChecked(True)
        # self.cluster_use_module.setToolTip(
        #     "Use the miblab SLURM module for picasso-workflow (recommended). Otherwise, use Heinrich's repository."
        # )
        # # self.cluster_use_module.connect(self.on_cluster_use_module_state_change)
        # cluster_config_layout.addWidget(self.cluster_use_module)

        # Cluster configuration widgets
        cluster_settings_layout = QtWidgets.QHBoxLayout()
        cluster_settings_widget = QtWidgets.QWidget()
        cluster_settings_widget.setLayout(cluster_settings_layout)
        run_on_cluster_layout.addWidget(cluster_settings_widget)

        # user name on cluster login node
        cluster_settings_layout.addWidget(
            QtWidgets.QLabel(
                "User name on cluster login node (default '$USER' as provided locally):"
            )
        )
        self.cluster_username_edit = QtWidgets.QLineEdit()
        self.cluster_username_edit.setPlaceholderText("e.g., $USER")
        defaulttext = CONFIG.get("LoginNodeUserNames", "$USER")
        if isinstance(defaulttext, dict):
            defaulttext = defaulttext.get(
                (list(CONFIG.get("SlurmLoginNodes", {})) or [""])[0], "$USER"
            )
        self.cluster_username_edit.setText(defaulttext)
        # self.cluster_username_edit.setMaximumWidth(100)
        cluster_settings_layout.addWidget(self.cluster_username_edit)

        # Guided SSH onboarding: generate/select a key, test the connection
        # before saving, run the one-time ssh-copy-id step, optionally push the
        # Confluence token, and persist the node to the per-user config.yaml.
        self.cluster_ssh_setup_button = QtWidgets.QPushButton(
            "Configure / Test connection…"
        )
        self.cluster_ssh_setup_button.setToolTip(
            "Set up and test key-based SSH to the login node, then save it. "
            "Tests the connection before saving; guides you through "
            "ssh-copy-id if the key is not yet installed."
        )
        self.cluster_ssh_setup_button.clicked.connect(
            self._configure_ssh_from_run_tab
        )
        cluster_settings_layout.addWidget(self.cluster_ssh_setup_button)

        self.slurm_email_edit = QtWidgets.QLineEdit()
        self.slurm_email_edit.setPlaceholderText("e.g., you@institute.edu")
        defaulttext = CONFIG.get("SlurmDefault", {}).get("email", "")
        self.slurm_email_edit.setText(defaulttext)
        # self.cluster_username_edit.setMaximumWidth(100)
        cluster_settings_layout.addWidget(self.slurm_email_edit)

        slurm_buttons = QtWidgets.QHBoxLayout()
        self.slurm_buttons_widget = QtWidgets.QWidget()
        self.slurm_buttons_widget.setLayout(slurm_buttons)
        run_on_cluster_layout.addWidget(self.slurm_buttons_widget)

        estimate_start_button = QtWidgets.QPushButton(
            "Estimate Start on Cluster"
        )
        slurm_buttons.addWidget(estimate_start_button)
        estimate_start_button.clicked.connect(self.estimate_start)

        start_slurm_button = QtWidgets.QPushButton("Start Workflow on Cluster")
        slurm_buttons.addWidget(start_slurm_button)
        start_slurm_button.clicked.connect(self.start_slurm)

        queue_info_button = QtWidgets.QPushButton("Show Queue Info")
        queue_info_button.clicked.connect(self.on_show_queue_info)
        slurm_buttons.addWidget(queue_info_button)

        # Job management buttons
        job_management_buttons = QtWidgets.QHBoxLayout()
        job_management_widget = QtWidgets.QWidget()
        job_management_widget.setLayout(job_management_buttons)
        run_on_cluster_layout.addWidget(job_management_widget)

        cancel_job_button = QtWidgets.QPushButton("Cancel Job")
        cancel_job_button.clicked.connect(self.on_cancel_job)
        job_management_buttons.addWidget(cancel_job_button)

        job_status_button = QtWidgets.QPushButton("Show Job Status")
        job_status_button.clicked.connect(self.on_show_job_status)
        job_management_buttons.addWidget(job_status_button)

        list_jobs_button = QtWidgets.QPushButton("List All Jobs")
        list_jobs_button.clicked.connect(self.on_list_jobs)
        job_management_buttons.addWidget(list_jobs_button)

        # Job ID input field
        job_id_layout = QtWidgets.QHBoxLayout()
        job_id_widget = QtWidgets.QWidget()
        job_id_widget.setLayout(job_id_layout)
        run_on_cluster_layout.addWidget(job_id_widget)

        job_id_label = QtWidgets.QLabel("Current Job ID:")
        job_id_layout.addWidget(job_id_label)

        self.job_id_input = QtWidgets.QLineEdit()
        self.job_id_input.setPlaceholderText(
            "Enter job ID or auto-filled from submission"
        )
        job_id_layout.addWidget(self.job_id_input, stretch=1)

        run_on_cluster_layout.addStretch(1)

        run_locally_tab = QtWidgets.QWidget()
        run_locally_layout = QtWidgets.QVBoxLayout(run_locally_tab)
        self.run_tabs.addTab(self._scroll_wrap(run_locally_tab), "Run locally")
        self.run_tabs.setTabToolTip(
            1,
            "Run the workflow on this machine, in the GUI's Python "
            "environment. Progress and run information appear below.",
        )
        local_info = QtWidgets.QLabel(
            "Runs the generated start_workflow.py on this machine, with "
            f"the GUI's Python environment:\n{sys.executable}\n"
            "Output is logged to local_run.log in the results folder; "
            "live progress and run information are shown below (shared "
            "with cluster runs)."
        )
        local_info.setWordWrap(True)
        local_info.setStyleSheet("color: #666;")
        run_locally_layout.addWidget(local_info)
        # Site-wide policy: an admin may disable local execution (cluster-only)
        # via AllowLocalExecution: false in the all-users config. Read from the
        # site config ONLY, so a per-user config can't re-enable it. When off,
        # show a notice and disable the Start button (start_locally() also
        # enforces it, so no shortcut bypasses the policy).
        self._local_exec_allowed = allow_local_execution()
        if not self._local_exec_allowed:
            local_policy = QtWidgets.QLabel(
                "Local execution is disabled by the site-wide configuration "
                "(AllowLocalExecution: false). Submit this workflow on the "
                "cluster instead."
            )
            local_policy.setWordWrap(True)
            local_policy.setStyleSheet("color: #c62828; font-weight: bold;")
            run_locally_layout.addWidget(local_policy)
        local_buttons = QtWidgets.QHBoxLayout()
        self.local_buttons_widget = QtWidgets.QWidget()
        self.local_buttons_widget.setLayout(local_buttons)
        run_locally_layout.addWidget(self.local_buttons_widget)
        start_locally_button = QtWidgets.QPushButton("Start Workflow locally")
        start_locally_button.setEnabled(self._local_exec_allowed)
        self.start_locally_button = start_locally_button
        local_buttons.addWidget(start_locally_button)
        start_locally_button.clicked.connect(self.start_locally)
        stop_local_button = QtWidgets.QPushButton("Stop after current module")
        stop_local_button.setToolTip(
            "Request a graceful stop: the local workflow finishes the "
            "current module, saves its state, and exits cleanly at the "
            "next module boundary. The run can be continued later with "
            "'Continue previous run (resume)'."
        )
        local_buttons.addWidget(stop_local_button)
        stop_local_button.clicked.connect(self.on_stop_local_run)
        kill_local_button = QtWidgets.QPushButton("Kill local run")
        kill_local_button.setToolTip(
            "Terminate the local workflow process immediately (the current "
            "module's results are lost; saved checkpoints remain usable "
            "for a resume)."
        )
        local_buttons.addWidget(kill_local_button)
        kill_local_button.clicked.connect(self.on_kill_local_run)
        show_log_button = QtWidgets.QPushButton("Show log tail")
        show_log_button.setToolTip(
            "Append the last lines of local_run.log to the run "
            "information below."
        )
        local_buttons.addWidget(show_log_button)
        show_log_button.clicked.connect(self.on_show_local_log)
        run_locally_layout.addStretch(1)

        # Live progress and run information are shared between the cluster
        # and local run modes (the monitor already fuses both sources), so
        # they live below the run sub-tabs rather than inside one of them.
        shared_run_widget = QtWidgets.QWidget()
        shared_run_layout = QtWidgets.QVBoxLayout(shared_run_widget)
        shared_run_layout.setContentsMargins(0, 0, 0, 0)
        self._build_progress_monitor(shared_run_layout)
        # Clickable link to the run's Confluence report page (populated by the
        # monitor from progress.json's report_url; hidden until available).
        self.confluence_link_label = QtWidgets.QLabel()
        self.confluence_link_label.setOpenExternalLinks(True)
        self.confluence_link_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
        )
        self.confluence_link_label.setVisible(False)
        shared_run_layout.addWidget(self.confluence_link_label)
        info_row = QtWidgets.QHBoxLayout()
        info_col = QtWidgets.QVBoxLayout()
        info_col.addWidget(QtWidgets.QLabel("Run information:"))
        self.job_info_display = QtWidgets.QTextEdit()
        self.job_info_display.setReadOnly(True)
        self.job_info_display.setMaximumHeight(200)
        info_col.addWidget(self.job_info_display)
        info_row.addLayout(info_col, 1)
        # error details: failed modules' tracebacks, filled by the monitor
        error_col = QtWidgets.QVBoxLayout()
        error_col.addWidget(QtWidgets.QLabel("Error details:"))
        self.error_details_display = QtWidgets.QTextEdit()
        self.error_details_display.setReadOnly(True)
        self.error_details_display.setMaximumHeight(200)
        self.error_details_display.setLineWrapMode(
            QtWidgets.QTextEdit.LineWrapMode.NoWrap
        )
        mono = QtGui.QFont("Monospace")
        mono.setStyleHint(QtGui.QFont.StyleHint.TypeWriter)
        self.error_details_display.setFont(mono)
        self.error_details_display.setPlaceholderText(
            "Tracebacks of failed modules appear here."
        )
        error_col.addWidget(self.error_details_display)
        info_row.addLayout(error_col, 1)
        shared_run_layout.addLayout(info_row)
        run_layout.addWidget(shared_run_widget, 3, 0, 1, 4)

        # Results tab: browse a run folder, (re)generate its HTML report
        # from the saved state, and view/open it -- no Confluence needed.
        results_tab = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(results_tab)
        self.tabs.addTab(self._scroll_wrap(results_tab), "Results")
        self._build_results_tab(results_tab)

        # Render tab: explore a run's saved localizations with the embedded
        # picasso Render canvas. The embedded render window is created lazily
        # (on first render), so building this tab is cheap.
        from picasso_workflow.render_tab import RenderTab

        self.render_tab = RenderTab(self)
        self.tabs.addTab(self.render_tab, "Render")

        # Doctor tab: read-only diagnostics (config/.env sources, logfile,
        # versions, connection settings) plus opt-in Confluence connection
        # tests. Entirely passive to build; makes no network calls on open.
        from picasso_workflow.doctor_tab import DoctorTab

        self.doctor_tab = DoctorTab(self)
        self.tabs.addTab(self.doctor_tab, "Doctor")
        # refresh the render tab's run list when it is first shown / selected
        self.tabs.currentChanged.connect(self._on_main_tab_changed)

        # Check (off-thread) whether a newer release is on GitHub; reveals the
        # update banner if so. Fully passive and fail-soft -- never blocks
        # startup or shows anything when offline / up to date.
        self._update_thread = None
        # True while a self-update check is in flight; a watchdog clears it so
        # "Checking…" can't hang if the network fetch stalls (see below).
        self._self_update_pending = False
        # The cluster-image dropdown auto-populates (off-thread) the first time
        # the "Run on SLURM Cluster" sub-tab is shown; these back that.
        self._cluster_image_thread = None
        self._cluster_images_autolisted = False
        self.run_tabs.currentChanged.connect(
            lambda *_: self._maybe_autolist_cluster_images()
        )
        # Join background threads on quit (destroying a live QThread aborts the
        # process). Connected ONCE here -- the startup check, the on-demand
        # Help check and the manual "List" button all reuse their one thread
        # slot, so a per-use connect would accumulate duplicate handlers.
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._stop_update_thread)
            app.aboutToQuit.connect(self._stop_cluster_image_thread)
        self._report_prior_update_outcome()
        self._start_update_check()

        # Tools menu: the cluster admin console (shared-mount Apptainer images,
        # SLURM queue, disk usage). The Tools menu always carries the
        # Manual → Workflow wizard; the Admin console below it is cluster-admin
        # tooling, HIDDEN unless config AdminConsole.enabled is true (the
        # standalone `picasso-workflow-admin-gui` command still works
        # regardless). A malformed / missing AdminConsole degrades to hidden.
        tools_menu = self.menuBar().addMenu("Tools")
        _admin_cfg = CONFIG.get("AdminConsole")
        # Require an explicit boolean true -- a stray `enabled: "no"` (a truthy
        # string) must NOT reveal the menu.
        if isinstance(_admin_cfg, dict) and _admin_cfg.get("enabled") is True:
            tools_menu.addAction("Admin console…", self._open_admin_console)
        tools_menu.addAction(
            "Manual → Workflow…", self._open_manual_to_workflow_wizard
        )

        # Help menu: re-openable onboarding + a shortcut to the settings file.
        help_menu = self.menuBar().addMenu("Help")
        help_menu.addAction("Getting Started…", self._show_getting_started)
        help_menu.addAction(
            "Open my settings file…",
            lambda: GettingStartedDialog.open_user_config(self),
        )
        help_menu.addAction(
            "Open site-wide config (all users)…",
            lambda: GettingStartedDialog.open_site_config(self),
        )
        help_menu.addAction(
            "Reload settings file", self._reload_config_into_ui
        )
        help_menu.addAction("Check for updates…", self._check_for_updates)
        # On first launch, show the onboarding guide once the window is up.
        QtCore.QTimer.singleShot(0, self._maybe_show_getting_started)

        # select files to process
        # Single Workflow only: choose how input data is provided - an
        # explicit file list, auto-detection from the results folder, or
        # no input files at all (the workflow runs once and its modules
        # load any data themselves).
        self.files_mode_label = QtWidgets.QLabel("Input files:")
        self.files_mode_combo = QtWidgets.QComboBox()
        self.files_mode_combo.addItems(
            [
                "Specify input files",
                "Auto-detect input files",
                "No input files (run once)",
            ]
        )
        self.files_mode_combo.setToolTip(
            "Specify input files: use the explicit file list below.\n"
            "Auto-detect input files: the generated script scans the "
            "results folder for DNA-PAINT raw files at run time.\n"
            "No input files: run the workflow exactly once with no "
            "dataset, for workflows whose modules load data themselves."
        )
        self.files_mode_combo.currentIndexChanged.connect(
            self._on_files_mode_changed
        )
        self.files_box.addWidget(self.files_mode_label, 0, 0)
        self.files_box.addWidget(self.files_mode_combo, 0, 1, 1, 2)

        # Create button container for dynamic button layout. A grid (rather
        # than a single row) lets the many aggregation buttons wrap onto
        # several rows so their labels stay readable on a narrow window.
        self.file_buttons_widget = QtWidgets.QWidget()
        self.file_buttons_layout = QtWidgets.QGridLayout(
            self.file_buttons_widget
        )
        self.file_buttons_layout.setContentsMargins(0, 0, 0, 0)
        self.files_box.addWidget(self.file_buttons_widget, 1, 0, 1, 3)

        # Initial buttons for Single Workflow. These are (re)created and laid
        # out by _update_file_buttons, called once during setup via
        # _on_workflow_type_changed.
        self.add_files_button = QtWidgets.QPushButton("Add files")
        self.add_files_button.clicked.connect(self.add_files)
        self.remove_files_button = QtWidgets.QPushButton("Remove selected")
        self.remove_files_button.clicked.connect(self.remove_selected_files)
        self.clear_files_button = QtWidgets.QPushButton("Clear list")
        self.clear_files_button.clicked.connect(self.clear_file_list)

        d = {"Name1": "/path/to/file1.txt", "Name2": "/path/to/file2.txt"}
        self.files_table = DroppableTableWidget()
        self.files_table.filesDropped.connect(self._on_files_dropped_table)
        self.files_table.setColumnCount(2)
        self.files_table.setHorizontalHeaderLabels(["Name", "File Path"])
        # Configure column stretching - Name column resizes to contents, File Path column stretches
        header = self.files_table.horizontalHeader()
        header.setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        # Size the File Path column to its content (rather than stretching to
        # fit) so long paths overflow and a horizontal scrollbar appears,
        # keeping the full path reachable on a narrow window.
        header.setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.files_table.setHorizontalScrollMode(
            QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        dict_to_table(d, self.files_table)
        # Store delegate as instance variable to prevent garbage collection
        self.file_path_delegate = FilePathDelegate(self)
        self.files_table.setItemDelegateForColumn(1, self.file_path_delegate)

        # Create QStackedWidget to hold all file selection widgets
        self.files_stack = QtWidgets.QStackedWidget()
        self.files_box.addWidget(self.files_stack, 2, 0, 1, 3)

        # Add existing table to stack (index 0 - Single Workflow)
        self.files_stack.addWidget(self.files_table)

        # Create tree for Aggregation Workflow (index 1)
        self.files_tree_agg = DroppableTreeWidget()
        self.files_tree_agg.filesDropped.connect(self._on_files_dropped_tree)
        self.files_tree_agg.fileMoved.connect(self._on_file_moved_tree)
        self.files_tree_agg.setColumnCount(3)
        self.files_tree_agg.setHeaderLabels(
            ["Dataset", "Channel", "File Path"]
        )
        header_agg = self.files_tree_agg.header()
        header_agg.setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header_agg.setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        # Let the File Path column grow past the viewport (and scroll) rather
        # than stretch-to-fit; the last section stretches by default on trees,
        # so turn that off first.
        header_agg.setStretchLastSection(False)
        header_agg.setSectionResizeMode(
            2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.files_tree_agg.setHorizontalScrollMode(
            QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.file_path_delegate_tree_agg = FilePathDelegate(self)
        self.files_tree_agg.setItemDelegateForColumn(
            2, self.file_path_delegate_tree_agg
        )
        self.files_tree_agg.setAlternatingRowColors(True)
        self.files_tree_agg.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.files_stack.addWidget(self.files_tree_agg)

        # Create tree for Investigation Workflow (index 2)
        self.files_tree_inv = DroppableTreeWidget()
        self.files_tree_inv.filesDropped.connect(self._on_files_dropped_tree)
        self.files_tree_inv.fileMoved.connect(self._on_file_moved_tree)
        self.files_tree_inv.setColumnCount(4)
        self.files_tree_inv.setHeaderLabels(
            ["Dataset", "Channel", "File Path", "Condition"]
        )
        header_inv = self.files_tree_inv.header()
        header_inv.setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header_inv.setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        # Size the File Path column to content so long paths overflow and a
        # horizontal scrollbar appears instead of truncating. The path is not
        # the last column here, so leave stretchLastSection on: the trailing
        # Condition column absorbs the slack when paths are short (no dead
        # band), while a long path still overflows and triggers the scrollbar.
        header_inv.setSectionResizeMode(
            2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header_inv.setSectionResizeMode(
            3, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.files_tree_inv.setHorizontalScrollMode(
            QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.file_path_delegate_tree_inv = FilePathDelegate(self)
        self.files_tree_inv.setItemDelegateForColumn(
            2, self.file_path_delegate_tree_inv
        )
        self.files_tree_inv.setAlternatingRowColors(True)
        self.files_tree_inv.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.files_stack.addWidget(self.files_tree_inv)

        # Initialize tree data structure.
        #
        # ``tile_params`` holds optional per-channel parameter columns
        # (beyond the file path) that let different channels use different
        # values for a single-dataset module parameter (e.g. a per-channel
        # cluster ``min_locs``). Each entry is::
        #
        #     tile_params[name] = {
        #         "scope": "channel" | "cell",
        #         "default": <value used when a cell is left blank>,
        #         "values": {channel: value}                 # scope "channel"
        #                or {dataset: {channel: value}},      # scope "cell"
        #     }
        #
        # They are flattened, one value per dataset x channel tile, into the
        # ``single_dataset_tileparameters`` dict alongside ``#tags`` and
        # ``filepath`` and referenced from a module spec via
        # ``("$$map", <name>, <default>)``. Scope ``channel`` broadcasts one
        # value across all datasets of a channel; scope ``cell`` holds a
        # distinct value per (dataset, channel) cell.
        self.tree_data = {
            "datasets": [],
            "channels": [],
            "file_paths": {},
            "conditions": {},
            "tile_params": {},
        }

        # Connect item changed signal for real-time updates
        self.files_tree_agg.itemChanged.connect(self._on_tree_item_changed)
        self.files_tree_inv.itemChanged.connect(self._on_tree_item_changed)

        # adding modules. The Current Module editor and the workflow module
        # list below it are placed in a vertical splitter so the divider
        # between them can be dragged.
        self.current_module = QtWidgets.QGroupBox("Current Module")
        current_layout = QtWidgets.QVBoxLayout(self.current_module)
        self.modules_splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        self.modules_splitter.setChildrenCollapsible(False)
        self.modules_splitter.addWidget(self.current_module)
        self.modules_box.addWidget(self.modules_splitter, 0, 0)

        self.module_combobox = QtWidgets.QComboBox()
        self.module_combobox.addItem("Select module")
        # the set toggle (checkbox below) starts on the classic set;
        # _refresh_module_palette rebuilds the palette when it is toggled
        self.module_combobox.addItems(
            [
                name
                for name in self.module_descriptor.get_module_names()
                if not self._is_hidden_by_module_set(name, False)
                and not self._is_experimental(name)
            ]
        )
        # Make the (long) palette searchable: type any substring of a module
        # name (e.g. "gol" -> "find_gold") to filter the dropdown live. Editable
        # with no-insert so typing never adds a bogus item; the completer is
        # bound to the combo's model, so it follows _refresh_module_palette.
        self.module_combobox.setEditable(True)
        self.module_combobox.setInsertPolicy(
            QtWidgets.QComboBox.InsertPolicy.NoInsert
        )
        _mod_completer = self.module_combobox.completer()
        _mod_completer.setCompletionMode(
            QtWidgets.QCompleter.CompletionMode.PopupCompletion
        )
        _mod_completer.setFilterMode(Qt.MatchFlag.MatchContains)
        _mod_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.module_combobox.currentTextChanged.connect(self.on_module_changed)
        current_layout.addWidget(self.module_combobox)

        # Toggle between the two module sets: unchecked = classic
        # picasso-workflow modules, checked = the native-picasso set
        # (picasso_* names) plus the data loaders and savers.
        self.show_picasso_set_checkbox = QtWidgets.QCheckBox(
            "Only show native-picasso (picasso_*) modules"
        )
        self.show_picasso_set_checkbox.setToolTip(
            "Toggle the module palette between the classic picasso-workflow "
            "modules and the native-picasso set, which mirrors the picasso "
            "CLI/library operations with the exact picasso parameter names "
            "and defaults (shown together with the data loaders and "
            "savers). The sets can be mixed in one workflow by toggling "
            "while building it."
        )
        self.show_picasso_set_checkbox.setChecked(False)
        self.show_picasso_set_checkbox.toggled.connect(
            lambda _checked: self._refresh_module_palette()
        )
        current_layout.addWidget(self.show_picasso_set_checkbox)

        # Branch-id selector: shown only when a branch sub-module is selected,
        # to choose which branch's per-branch ("$branch", [...]) parameter
        # values are displayed/edited.
        self.branch_id_container = QtWidgets.QWidget()
        _branch_id_layout = QtWidgets.QHBoxLayout(self.branch_id_container)
        _branch_id_layout.setContentsMargins(0, 0, 0, 0)
        _branch_id_layout.addWidget(QtWidgets.QLabel("Branch id:"))
        self.branch_id_combobox = QtWidgets.QComboBox()
        self.branch_id_combobox.setToolTip(
            "Which branch's per-branch parameter values to show/edit. "
            "Branch-specific parameters are highlighted."
        )
        self.branch_id_combobox.currentIndexChanged.connect(
            self._on_branch_id_changed
        )
        _branch_id_layout.addWidget(self.branch_id_combobox)
        _branch_id_layout.addStretch()
        self.branch_id_container.setVisible(False)
        current_layout.addWidget(self.branch_id_container)

        # "Join module" toggle: shown when a branch sub-module is selected.
        # Checking it moves the sub-module into the branch's join section (a
        # fan-in module that runs once after all branches); unchecking moves it
        # back to the per-branch section.
        self.join_module_container = QtWidgets.QWidget()
        _join_layout = QtWidgets.QHBoxLayout(self.join_module_container)
        _join_layout.setContentsMargins(0, 0, 0, 0)
        self.join_module_checkbox = QtWidgets.QCheckBox(
            "Join module (fan-in; runs once after all branches)"
        )
        self.join_module_checkbox.setToolTip(
            "Move this sub-module into the branch's join section (or back). "
            "Join modules run once after every branch and pool per-branch "
            "results via the $all wildcard."
        )
        self.join_module_checkbox.toggled.connect(self._on_join_module_toggled)
        _join_layout.addWidget(self.join_module_checkbox)
        _join_layout.addStretch()
        self.join_module_container.setVisible(False)
        current_layout.addWidget(self.join_module_container)

        # "Run only on channels where <column>" control: restrict this
        # single-dataset module to channels where a per-channel boolean
        # tile-parameter column is set. Shown only for a selected top-level
        # single-dataset module in an aggregation/investigation workflow (the
        # only place channels exist). Stored on the module as the reserved
        # "#run_on_channels" key and compiled into a conditional_branch at run
        # time (see util.compile_channel_restrictions).
        self.run_on_channels_container = QtWidgets.QWidget()
        _roc_layout = QtWidgets.QHBoxLayout(self.run_on_channels_container)
        _roc_layout.setContentsMargins(0, 0, 0, 0)
        self.run_on_channels_checkbox = QtWidgets.QCheckBox(
            "Run only on channels where"
        )
        self.run_on_channels_checkbox.setToolTip(
            "Restrict this single-dataset module to a subset of channels; the "
            "others skip it while the aggregation workflow still runs on all "
            "of them. Downstream modules must tolerate the skipped channels."
        )
        self.run_on_channels_checkbox.toggled.connect(
            self._on_run_on_channels_toggled
        )
        # Mode: match channels by a name substring (the common case) or by a
        # per-channel boolean column (advanced).
        self.run_on_channels_mode = QtWidgets.QComboBox()
        self.run_on_channels_mode.addItems(["name contains", "column is set"])
        self.run_on_channels_mode.setToolTip(
            "name contains: run on channels whose name includes the text "
            "(e.g. 'GFP'). column is set: run where a per-channel boolean "
            "column (ticked in 'Per-Channel Params…') is true."
        )
        self.run_on_channels_mode.currentIndexChanged.connect(
            self._on_run_on_channels_mode_changed
        )
        self.run_on_channels_name = QtWidgets.QLineEdit()
        self.run_on_channels_name.setPlaceholderText("e.g. GFP")
        self.run_on_channels_name.setToolTip(
            "Run only on channels whose name (tag) contains this text."
        )
        self.run_on_channels_name.textEdited.connect(
            self._on_run_on_channels_name_changed
        )
        self.run_on_channels_combo = QtWidgets.QComboBox()
        self.run_on_channels_combo.setToolTip(
            "Per-channel boolean column deciding where this module runs."
        )
        self.run_on_channels_combo.currentIndexChanged.connect(
            self._on_run_on_channels_column_changed
        )
        # Stack the name field and the column dropdown; the mode selects which.
        self.run_on_channels_stack = QtWidgets.QStackedWidget()
        self.run_on_channels_stack.addWidget(self.run_on_channels_name)
        self.run_on_channels_stack.addWidget(self.run_on_channels_combo)
        _roc_layout.addWidget(self.run_on_channels_checkbox)
        _roc_layout.addWidget(self.run_on_channels_mode)
        _roc_layout.addWidget(self.run_on_channels_stack, 1)
        self.run_on_channels_container.setVisible(False)
        current_layout.addWidget(self.run_on_channels_container)
        # label describing the module selected. Rendered as word-wrapped
        # rich text inside its own scroll area so long descriptions stay
        # readable and the divider below can resize the region.
        self.current_module_desc = QtWidgets.QLabel("No module selected")
        self.current_module_desc.setTextFormat(Qt.TextFormat.RichText)
        self.current_module_desc.setWordWrap(True)
        self.current_module_desc.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.current_module_desc.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
        )
        self.current_module_desc.setOpenExternalLinks(True)
        self.current_module_desc.setContentsMargins(4, 4, 4, 4)
        desc_scroll = QtWidgets.QScrollArea()
        desc_scroll.setWidget(self.current_module_desc)
        desc_scroll.setWidgetResizable(True)
        desc_scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        desc_scroll.setMinimumHeight(60)

        # parameters section (scrollable)
        module_parameters = QtWidgets.QWidget()
        self.module_parameters_layout = QtWidgets.QVBoxLayout(
            module_parameters
        )
        self.module_parameters_layout.addStretch()  # Push widgets to top

        # Wrap in scroll area
        parameters_scroll = QtWidgets.QScrollArea()
        parameters_scroll.setWidget(module_parameters)
        parameters_scroll.setWidgetResizable(True)
        parameters_scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        parameters_scroll.setMinimumHeight(100)

        # Draggable horizontal divider between the module description and
        # its parameters.
        desc_params_splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        desc_params_splitter.setChildrenCollapsible(False)
        desc_params_splitter.addWidget(desc_scroll)
        desc_params_splitter.addWidget(parameters_scroll)
        desc_params_splitter.setStretchFactor(0, 0)
        desc_params_splitter.setStretchFactor(1, 1)
        current_layout.addWidget(desc_params_splitter)
        # button to add the selected module (or save edits to the selected
        # existing module -- label/behaviour switch via _on_module_button)
        self.add_module_button = QtWidgets.QPushButton("Add module")
        current_layout.addWidget(self.add_module_button)
        self.add_module_button.clicked.connect(self._on_module_button)
        self.add_module_button.setEnabled(False)

        # widget showing the workflow
        self.workflow_tabs = QtWidgets.QTabWidget()
        single_workflow_tab = QtWidgets.QWidget()
        single_workflow_layout = QtWidgets.QVBoxLayout(single_workflow_tab)
        self.workflow_tabs.addTab(
            single_workflow_tab, "Single Dataset Workflow"
        )
        self.single_workflow_list = QtWidgets.QListWidget()
        self.single_workflow_list.currentRowChanged.connect(
            self._on_workflow_selection_changed
        )
        self.single_workflow_list.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.single_workflow_list.customContextMenuRequested.connect(
            lambda pos: self._show_workflow_context_menu(
                self.single_workflow_list, "single", pos
            )
        )
        single_workflow_layout.addWidget(self.single_workflow_list)

        aggregation_workflow_tab = QtWidgets.QWidget()
        aggregation_workflow_layout = QtWidgets.QVBoxLayout(
            aggregation_workflow_tab
        )
        self.workflow_tabs.addTab(
            aggregation_workflow_tab, "Aggregation Workflow"
        )
        self.aggregation_workflow_list = QtWidgets.QListWidget()
        self.aggregation_workflow_list.currentRowChanged.connect(
            self._on_workflow_selection_changed
        )
        self.aggregation_workflow_list.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.aggregation_workflow_list.customContextMenuRequested.connect(
            lambda pos: self._show_workflow_context_menu(
                self.aggregation_workflow_list, "aggregation", pos
            )
        )
        aggregation_workflow_layout.addWidget(self.aggregation_workflow_list)
        # Add workflow tabs to the splitter below the current-module editor.
        self.modules_splitter.addWidget(self.workflow_tabs)
        self.modules_splitter.setStretchFactor(0, 0)
        self.modules_splitter.setStretchFactor(1, 1)
        # Give the workflow module list the larger initial share: the editor
        # above only needs room for the combobox, description and a few
        # parameter rows, while the list grows with the workflow. (Qt
        # distributes these as proportions scaled to the real height.)
        self.modules_splitter.setSizes([320, 520])
        # Connect tab change signal
        self.workflow_tabs.currentChanged.connect(
            self._on_workflow_tab_changed
        )

        investigation_workflow_tab = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(investigation_workflow_tab)
        self.workflow_tabs.addTab(investigation_workflow_tab, "Investigation")

        # Set initial tab states based on default workflow type
        self._on_workflow_type_changed(self.workflow_type.currentIndex())

        # Scope-filter the module palette for the initial tab.
        self._refresh_module_palette()

        # buttons for workflow manipulation
        workflow_buttons = QtWidgets.QHBoxLayout()
        self.workflow_buttons_widget = QtWidgets.QWidget()
        self.workflow_buttons_widget.setLayout(workflow_buttons)
        self.modules_box.addWidget(self.workflow_buttons_widget, 1, 0)
        remove_selected_button = QtWidgets.QPushButton("Remove selected")
        workflow_buttons.addWidget(remove_selected_button)
        remove_selected_button.clicked.connect(self.remove_selected)
        move_up_button = QtWidgets.QPushButton("Move up")
        workflow_buttons.addWidget(move_up_button)
        move_up_button.clicked.connect(self.move_up)
        move_down_button = QtWidgets.QPushButton("Move down")
        workflow_buttons.addWidget(move_down_button)
        move_down_button.clicked.connect(self.move_down)
        check_consistency_button = QtWidgets.QPushButton("Check consistency")
        check_consistency_button.setToolTip(
            "Verify that all '$get_prior_result' back-references in the "
            "single and aggregation workflows point at the correct modules."
        )
        workflow_buttons.addWidget(check_consistency_button)
        check_consistency_button.clicked.connect(
            self.check_workflow_consistency
        )

        self.addl_options_widget = QtWidgets.QWidget()
        self.addl_options_layout = QtWidgets.QHBoxLayout(
            self.addl_options_widget
        )
        self.addl_options_layout.setContentsMargins(0, 0, 0, 0)
        self.modules_box.addWidget(self.addl_options_widget, 2, 0)

        # Add options
        self.always_save = QtWidgets.QCheckBox(
            "Save localizations after every module."
        )
        self.addl_options_layout.addWidget(self.always_save)

        self.continue_previous = QtWidgets.QCheckBox(
            "Continue previous run (resume)."
        )
        self.continue_previous.setToolTip(
            "Resume the latest run in the results folder instead of "
            "starting from scratch: previously succeeded modules are "
            "skipped, saved localizations are restored from the last "
            "checkpoint, and modules with changed parameters re-run."
        )
        self.addl_options_layout.addWidget(self.continue_previous)

        # Stepwise development: run the workflow only up to a chosen module,
        # inspect the results, adjust parameters, then step on. Each step is
        # a normal (local or cluster) launch that resumes the previous one,
        # so "Continue previous run" is forced on while stepping.
        self.stepwise_enable = QtWidgets.QCheckBox("Run only up to module:")
        self.stepwise_enable.setToolTip(
            "Stepwise workflow development: stop cleanly after the chosen "
            "module instead of running the whole pipeline. The boundary "
            "module saves its localizations as a checkpoint; inspect the "
            "results, adjust parameters, pick a later module and start "
            "again (locally or on the cluster) to continue from there. "
            "Modules whose parameters you changed re-run automatically.\n"
            "Tip: right-click a module in the workflow list to run up to "
            "it directly."
        )
        self.addl_options_layout.addWidget(self.stepwise_enable)
        self.stepwise_target = QtWidgets.QComboBox()
        self.stepwise_target.setEnabled(False)
        self.stepwise_target.setToolTip(
            "The last module to run in this step. Everything after it stays "
            "pending until a later step."
        )
        self.addl_options_layout.addWidget(self.stepwise_target)
        self.stepwise_enable.toggled.connect(self._on_stepwise_toggled)
        self._refresh_stepwise_targets()

        # resize the widgets
        # Keep a sensible minimum width, but let the splitters drive height.
        self.current_module.setMinimumWidth(500)
        self.current_module.setMinimumHeight(180)

        # Initially disable file and module widgets until results folder is selected
        self._set_widgets_enabled(False)

    def add_dataset(self):
        """Add new dataset with prompt for name."""
        dataset_name, ok = QtWidgets.QInputDialog.getText(
            self, "Add Dataset", "Enter dataset name:"
        )

        if not ok or not dataset_name.strip():
            return

        dataset_name = dataset_name.strip()

        # Validate no underscores
        if "_" in dataset_name:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Name",
                "Dataset names cannot contain underscores.\n\n"
                "Underscores are used to separate dataset and channel names "
                "in the {dataset}_{channel} format.",
            )
            return

        if dataset_name in self.tree_data["datasets"]:
            QtWidgets.QMessageBox.warning(
                self, "Duplicate", f"Dataset '{dataset_name}' exists."
            )
            return

        # Add to data structure
        self.tree_data["datasets"].append(dataset_name)
        self.tree_data["file_paths"][dataset_name] = {}

        # Initialize all existing channels with empty paths
        for channel in self.tree_data["channels"]:
            self.tree_data["file_paths"][dataset_name][channel] = ""

        # Add to tree
        self._populate_tree_from_data()
        self._log_workflow_config_event(
            "tree.add_dataset", dataset=dataset_name
        )

    def add_channel(self):
        """Add new channel to ALL datasets."""
        channel_name, ok = QtWidgets.QInputDialog.getText(
            self, "Add Channel", "Enter channel name:"
        )

        if not ok or not channel_name.strip():
            return

        channel_name = channel_name.strip()

        # Validate no underscores
        if "_" in channel_name:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Name",
                "Channel names cannot contain underscores.\n\n"
                "Underscores are used to separate dataset and channel names "
                "in the {dataset}_{channel} format.",
            )
            return

        if channel_name in self.tree_data["channels"]:
            QtWidgets.QMessageBox.warning(
                self, "Duplicate", f"Channel '{channel_name}' exists."
            )
            return

        # Add to channels list
        self.tree_data["channels"].append(channel_name)

        # Add to all datasets
        for dataset in self.tree_data["datasets"]:
            self.tree_data["file_paths"][dataset][channel_name] = ""

        # Refresh tree
        self._populate_tree_from_data()
        self._log_workflow_config_event(
            "tree.add_channel", channel=channel_name
        )

    def remove_channel(self):
        """Remove selected channel from ALL datasets."""
        current_tree = self._get_current_tree_widget()
        if not current_tree:
            return

        selected = current_tree.selectedItems()

        if not selected:
            QtWidgets.QMessageBox.information(
                self, "No Selection", "Please select a channel to remove."
            )
            return

        # Get channel name from first selected item
        # Channel items are child items (have a parent)
        item = selected[0]
        if item.parent() is None:
            QtWidgets.QMessageBox.information(
                self,
                "Invalid Selection",
                "Please select a channel (not a dataset) to remove.",
            )
            return

        channel_name = item.text(1)

        if not channel_name:
            return

        # Confirm removal
        msg = f"Remove channel '{channel_name}' from all datasets?"
        if (
            QtWidgets.QMessageBox.question(self, "Confirm", msg)
            != QtWidgets.QMessageBox.StandardButton.Yes
        ):
            return

        # Remove from channels list
        if channel_name in self.tree_data["channels"]:
            self.tree_data["channels"].remove(channel_name)

        # Remove from all datasets
        for dataset in self.tree_data["datasets"]:
            if channel_name in self.tree_data["file_paths"][dataset]:
                del self.tree_data["file_paths"][dataset][channel_name]

        # Refresh tree
        self._populate_tree_from_data()
        self._log_workflow_config_event(
            "tree.remove_channel", channel=channel_name
        )

    # ------------------------------------------------------------------
    # Per-channel / per-cell tile parameters
    # ------------------------------------------------------------------
    def _tile_params(self):
        """Return the tile-parameter registry, tolerating older sessions."""
        return self.tree_data.setdefault("tile_params", {})

    def register_tile_param(self, name, scope="channel", default=None):
        """Declare a per-channel/per-cell parameter column.

        Parameters
        ----------
        name : str
            Column name, referenced from a module spec via
            ``("$$map", name, default)``. Reserved names ``filepath`` and
            ``#tags`` are rejected.
        scope : {"channel", "cell"}, optional
            ``"channel"`` broadcasts one value across all datasets of a
            channel; ``"cell"`` stores a distinct value per (dataset,
            channel). Default ``"channel"``.
        default : optional
            Value used for cells the user leaves blank, and emitted as the
            ``$$map`` default so the spec stays reusable.

        Returns
        -------
        dict
            The registry entry for ``name``.
        """
        if name in ("filepath", "#tags") or not name:
            raise ValueError(
                "'filepath' and '#tags' are built-in tile parameters."
            )
        if scope not in ("channel", "cell"):
            raise ValueError(f"Unknown tile-parameter scope: {scope!r}")
        entry = self._tile_params().setdefault(
            name, {"scope": scope, "default": default, "values": {}}
        )
        entry["scope"] = scope
        entry["default"] = default
        self._sync_tile_params()
        return entry

    def unregister_tile_param(self, name):
        """Remove a per-channel/per-cell parameter column."""
        self._tile_params().pop(name, None)

    def set_tile_param_value(self, name, value, channel, dataset=None):
        """Set the value of a tile parameter for a channel or cell."""
        entry = self._tile_params()[name]
        if entry["scope"] == "channel":
            entry["values"][channel] = value
        else:
            entry["values"].setdefault(dataset, {})[channel] = value

    def unset_tile_param_value(self, name, channel, dataset=None):
        """Clear an explicit value so the cell falls back to the default."""
        entry = self._tile_params()[name]
        if entry["scope"] == "channel":
            entry["values"].pop(channel, None)
        else:
            entry["values"].get(dataset, {}).pop(channel, None)

    def resolve_tile_param(self, name, dataset, channel):
        """Resolve a tile parameter for one (dataset, channel) tile.

        Returns the per-cell value, else the per-channel value, else the
        column default (mirrors the runtime precedence of ``$$map`` with a
        default).
        """
        entry = self._tile_params()[name]
        values = entry["values"]
        if entry["scope"] == "cell":
            cell = values.get(dataset, {})
            if channel in cell:
                return cell[channel]
        elif channel in values:
            return values[channel]
        return entry["default"]

    def _sync_tile_params(self):
        """Prune tile-parameter values for channels/datasets that are gone.

        Missing entries are intentionally left absent: ``resolve_tile_param``
        falls back to the column default, so channels added after a column
        was declared simply take the default until edited.
        """
        channels = set(self.tree_data.get("channels", []))
        datasets = set(self.tree_data.get("datasets", []))
        for entry in self._tile_params().values():
            values = entry["values"]
            if entry["scope"] == "channel":
                for ch in list(values):
                    if ch not in channels:
                        del values[ch]
            else:
                for ds in list(values):
                    if ds not in datasets:
                        del values[ds]
                        continue
                    for ch in list(values[ds]):
                        if ch not in channels:
                            del values[ds][ch]

    def rename_dataset(self):
        """Rename selected dataset with validation (no underscores)."""
        current_tree = self._get_current_tree_widget()
        if not current_tree:
            return

        selected = current_tree.selectedItems()

        if not selected:
            QtWidgets.QMessageBox.information(
                self, "No Selection", "Please select a dataset to rename."
            )
            return

        # Get dataset item (must be top-level, no parent)
        item = selected[0]
        if item.parent() is not None:
            QtWidgets.QMessageBox.information(
                self,
                "Invalid Selection",
                "Please select a dataset (not a channel) to rename.",
            )
            return

        old_name = item.text(0)

        # Prompt for new name
        new_name, ok = QtWidgets.QInputDialog.getText(
            self,
            "Rename Dataset",
            f"Enter new name for '{old_name}':",
            text=old_name,
        )

        if not ok or not new_name.strip():
            return

        new_name = new_name.strip()

        # Validate no underscores
        if "_" in new_name:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Name",
                "Dataset names cannot contain underscores.\n\n"
                "Underscores are used to separate dataset and channel names "
                "in the {dataset}_{channel} format.",
            )
            return

        # Check if already exists
        if new_name in self.tree_data["datasets"] and new_name != old_name:
            QtWidgets.QMessageBox.warning(
                self, "Duplicate", f"Dataset '{new_name}' already exists."
            )
            return

        # Update datasets list
        idx = self.tree_data["datasets"].index(old_name)
        self.tree_data["datasets"][idx] = new_name

        # Update file_paths (rename key)
        self.tree_data["file_paths"][new_name] = self.tree_data[
            "file_paths"
        ].pop(old_name)

        # Update conditions if exists (Investigation workflow)
        if old_name in self.tree_data["conditions"]:
            self.tree_data["conditions"][new_name] = self.tree_data[
                "conditions"
            ].pop(old_name)

        # Remap per-cell tile-parameter values keyed by dataset name
        for entry in self._tile_params().values():
            if entry["scope"] == "cell" and old_name in entry["values"]:
                entry["values"][new_name] = entry["values"].pop(old_name)

        # Refresh tree
        self._populate_tree_from_data()
        self._log_workflow_config_event(
            "tree.rename_dataset", old=old_name, new=new_name
        )

    def _channel_name_from_item(self, item):
        """Return the channel name a tree item represents, by position.

        ``_populate_tree_from_data`` creates one child per entry in
        ``tree_data["channels"]`` in that exact order, so a channel item's
        index under its dataset parent is its index into the channels list.
        Using the position (rather than ``item.text(1)``) is authoritative:
        it is correct even when the cell was just edited inline and column 1
        already holds the new, not-yet-committed name.

        Returns None if the item is not a channel row or is out of range.
        """
        dataset_item = item.parent()
        if dataset_item is None:
            return None
        child_index = dataset_item.indexOfChild(item)
        channels = self.tree_data["channels"]
        if 0 <= child_index < len(channels):
            return channels[child_index]
        return None

    def _rename_channel(self, old_name, new_name):
        """Rename a channel across ALL datasets, with validation.

        Shared by the "Rename Channel" button and inline (double-click)
        editing so both go through identical logic. On any validation
        failure the tree is repopulated from ``tree_data`` (reverting an
        inline edit) and False is returned. Returns True on success.
        """
        new_name = (new_name or "").strip()

        # No-op / empty: just resync the view (reverts a blanked inline edit).
        if not new_name or new_name == old_name:
            self._populate_tree_from_data()
            return False

        # Validate no underscores
        if "_" in new_name:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Name",
                "Channel names cannot contain underscores.\n\n"
                "Underscores are used to separate dataset and channel names "
                "in the {dataset}_{channel} format.",
            )
            self._populate_tree_from_data()
            return False

        # Check if already exists
        if new_name in self.tree_data["channels"]:
            QtWidgets.QMessageBox.warning(
                self, "Duplicate", f"Channel '{new_name}' already exists."
            )
            self._populate_tree_from_data()
            return False

        if old_name not in self.tree_data["channels"]:
            logger.warning(
                f"Cannot rename channel: '{old_name}' not found in "
                f"tree_data channels {self.tree_data['channels']}"
            )
            self._populate_tree_from_data()
            return False

        # Update channels list
        idx = self.tree_data["channels"].index(old_name)
        self.tree_data["channels"][idx] = new_name

        # Update file_paths for all datasets (rename inner key)
        for dataset in self.tree_data["datasets"]:
            if old_name in self.tree_data["file_paths"][dataset]:
                self.tree_data["file_paths"][dataset][new_name] = (
                    self.tree_data["file_paths"][dataset].pop(old_name)
                )

        # Remap tile-parameter values keyed by channel name
        for entry in self._tile_params().values():
            if entry["scope"] == "channel":
                if old_name in entry["values"]:
                    entry["values"][new_name] = entry["values"].pop(old_name)
            else:
                for cell in entry["values"].values():
                    if old_name in cell:
                        cell[new_name] = cell.pop(old_name)

        # Refresh tree
        self._populate_tree_from_data()
        self._log_workflow_config_event(
            "tree.rename_channel", old=old_name, new=new_name
        )
        return True

    def rename_channel(self):
        """Rename selected channel in ALL datasets with validation (no underscores)."""
        current_tree = self._get_current_tree_widget()
        if not current_tree:
            return

        # Use the focused item, not selectedItems()[0]: with
        # ExtendedSelection the latter returns items in tree order, so a
        # lingering selection on the first channel would always win.
        item = current_tree.currentItem()
        if item is None:
            selected = current_tree.selectedItems()
            item = selected[0] if selected else None

        if item is None:
            QtWidgets.QMessageBox.information(
                self, "No Selection", "Please select a channel to rename."
            )
            return

        # Get channel item (must have parent)
        if item.parent() is None:
            QtWidgets.QMessageBox.information(
                self,
                "Invalid Selection",
                "Please select a channel (not a dataset) to rename.",
            )
            return

        old_name = self._channel_name_from_item(item)
        if old_name is None:
            return

        # Prompt for new name
        new_name, ok = QtWidgets.QInputDialog.getText(
            self,
            "Rename Channel",
            f"Enter new name for channel '{old_name}':",
            text=old_name,
        )

        if not ok or not new_name.strip():
            return

        self._rename_channel(old_name, new_name)

    def remove_dataset(self):
        """Remove the selected dataset(s) and all of their channels."""
        current_tree = self._get_current_tree_widget()
        if not current_tree:
            return

        selected = current_tree.selectedItems()

        if not selected:
            QtWidgets.QMessageBox.information(
                self, "No Selection", "Please select a dataset to remove."
            )
            return

        # Top-level items are datasets; children are channels. Dedupe by
        # name: selecting several channels of one dataset also selects it
        # in some styles.
        datasets_to_remove = []
        for item in selected:
            if item.parent() is None:
                dataset_name = item.text(0)
                if dataset_name and dataset_name not in datasets_to_remove:
                    datasets_to_remove.append(dataset_name)

        if not datasets_to_remove:
            # A channel was selected. Removing its parent dataset would
            # discard far more than the user pointed at, so say so
            # instead - mirroring remove_channel's guard.
            QtWidgets.QMessageBox.information(
                self,
                "Invalid Selection",
                "Please select a dataset (not a channel) to remove.\n"
                "Use 'Remove Channel' to remove a channel.",
            )
            return

        names = ", ".join(f"'{d}'" for d in datasets_to_remove)
        msg = (
            f"Remove {len(datasets_to_remove)} dataset(s) and all their "
            f"channels?\n\n{names}"
        )
        if (
            QtWidgets.QMessageBox.question(self, "Confirm", msg)
            != QtWidgets.QMessageBox.StandardButton.Yes
        ):
            return

        for dataset_name in datasets_to_remove:
            if dataset_name in self.tree_data["datasets"]:
                self.tree_data["datasets"].remove(dataset_name)
            self.tree_data["file_paths"].pop(dataset_name, None)
            self.tree_data["conditions"].pop(dataset_name, None)

        # Repopulating runs _sync_tile_params, which prunes per-cell
        # values belonging to the removed datasets.
        self._populate_tree_from_data()
        self._log_workflow_config_event(
            "tree.remove_datasets", datasets=datasets_to_remove
        )

    def clear_tree(self):
        """Clear all items from the tree."""
        current_tree = self._get_current_tree_widget()
        if not current_tree:
            return

        if current_tree.topLevelItemCount() == 0:
            return

        reply = QtWidgets.QMessageBox.question(
            self,
            "Clear Tree",
            "Clear all datasets and channels?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
        )

        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        current_tree.clear()
        self.tree_data = {
            "datasets": [],
            "channels": [],
            "file_paths": {},
            "conditions": {},
            "tile_params": {},
        }
        self._log_workflow_config_event("tree.clear")

    def _get_current_tree_widget(self):
        """Get currently visible tree widget based on workflow type."""
        workflow_type = self.workflow_type.currentIndex()
        if workflow_type == 1:
            return self.files_tree_agg
        elif workflow_type == 2:
            return self.files_tree_inv
        return None

    def _flatten_tree_to_datasets(self, host_cluster, with_conditions=False):
        """Flatten the dataset x channel tree into a tileparameters dict.

        Produces the ``single_dataset_tileparameters`` mapping used by the
        aggregation/investigation workflows: ``#tags`` and ``filepath`` plus
        one list per declared per-channel/per-cell tile parameter, all
        aligned to the same dataset x channel tile order.

        Parameters
        ----------
        host_cluster : str or None
            Passed to the path parser to convert local paths for the run
            host.
        with_conditions : bool, optional
            If True (Investigation workflow), prefix each tag with the
            dataset's condition when one is set. Default False.

        Returns
        -------
        dict
            The tileparameters dict.
        """
        tags = []
        filepaths = []
        tile_names = list(self._tile_params())
        columns = {name: [] for name in tile_names}

        for dataset in self.tree_data["datasets"]:
            condition = (
                self.tree_data["conditions"].get(dataset, "")
                if with_conditions
                else ""
            )
            for channel in self.tree_data["channels"]:
                if condition:
                    tag = f"{condition}_{dataset}_{channel}"
                else:
                    tag = f"{dataset}_{channel}"
                tags.append(tag)

                file_path = self.tree_data["file_paths"][dataset][channel]
                if (file_path[0] == "'" and file_path[-1] == "'") or (
                    file_path[0] == '"' and file_path[-1] == '"'
                ):
                    file_path = file_path[1:-1]
                file_path = self.pathparser.convert_path(
                    file_path, host_cluster
                )
                filepaths.append(file_path)

                for name in tile_names:
                    columns[name].append(
                        self.resolve_tile_param(name, dataset, channel)
                    )

        datasets = {"#tags": tags, "filepath": filepaths}
        datasets.update(columns)
        return datasets

    def _populate_tree_from_data(self):
        """Populate tree widget from self.tree_data."""
        # Keep per-channel/per-cell tile-parameter values consistent with
        # the current set of datasets and channels.
        self._sync_tile_params()
        current_tree = self._get_current_tree_widget()
        if not current_tree:
            return

        # Block signals during population to avoid triggering itemChanged
        current_tree.blockSignals(True)
        try:
            current_tree.clear()

            for dataset in self.tree_data["datasets"]:
                dataset_item = QtWidgets.QTreeWidgetItem(current_tree)
                dataset_item.setText(0, dataset)
                dataset_item.setFlags(
                    dataset_item.flags() & ~Qt.ItemFlag.ItemIsEditable
                )

                for channel in self.tree_data["channels"]:
                    channel_item = QtWidgets.QTreeWidgetItem(dataset_item)
                    channel_item.setText(1, channel)
                    channel_item.setText(
                        2,
                        self.tree_data["file_paths"][dataset].get(channel, ""),
                    )

                    # Investigation workflow: add condition
                    if self.workflow_type.currentIndex() == 2:
                        channel_item.setText(
                            3, self.tree_data["conditions"].get(dataset, "")
                        )

                    # Make only File Path (and Condition) editable
                    flags = channel_item.flags() | Qt.ItemFlag.ItemIsEditable
                    channel_item.setFlags(flags)

                dataset_item.setExpanded(True)

        finally:
            current_tree.blockSignals(False)

        self._update_validation_display()
        # Channels or per-channel values may have changed - keep the
        # parameter rows' summaries in sync.
        self._refresh_param_summaries()

    def _on_tree_item_changed(self, item, column):
        """Handle tree item changes to update data structure."""
        if item.parent() is None:  # Dataset item
            return

        dataset_item = item.parent()
        dataset_name = dataset_item.text(0)
        channel_name = item.text(1)

        # Update data structure
        if column == 1:  # Channel renamed inline (double-click edit)
            # Resolve the pre-edit name by position (column 1 already holds
            # the new text), then funnel through the same core as the
            # "Rename Channel" button so behaviour is identical.
            old_name = self._channel_name_from_item(item)
            new_name = item.text(1)
            if old_name is not None:
                self._rename_channel(old_name, new_name)
            else:
                logger.debug(
                    "Could not resolve channel for inline rename to "
                    f"'{new_name}'"
                )
            return
        if column == 2:  # File Path
            file_path = item.text(2)
            self.tree_data["file_paths"][dataset_name][
                channel_name
            ] = file_path
            self._log_workflow_config_event(
                "tree.set_file_path",
                dataset=dataset_name,
                channel=channel_name,
                path=file_path,
            )
        elif column == 3:  # Condition (Investigation only)
            condition = item.text(3)
            self.tree_data["conditions"][dataset_name] = condition
            self._log_workflow_config_event(
                "tree.set_condition",
                dataset=dataset_name,
                condition=condition,
            )

        self._update_validation_display()

    def _on_files_dropped_table(self, file_paths):
        """Handle files dropped onto the Single Dataset table."""
        for path in file_paths:
            row = self.files_table.rowCount()
            self.files_table.insertRow(row)
            # Use basename as default name
            name = os.path.basename(path)
            self.files_table.setItem(row, 0, QtWidgets.QTableWidgetItem(name))
            self.files_table.setItem(row, 1, QtWidgets.QTableWidgetItem(path))
        self._log_workflow_config_event(
            "files_table.drop", n_added=len(file_paths), paths=list(file_paths)
        )

    def _on_files_dropped_tree(self, file_paths, target_item):
        """Handle files dropped onto the Aggregation/Investigation tree."""
        if not target_item:
            return

        # Determine if target is a dataset or channel item
        if target_item.parent() is None:
            # Dropped on dataset item - distribute files across channels
            dataset_name = target_item.text(0)
            channels = self.tree_data["channels"]
            if not channels:
                return

            for i, path in enumerate(file_paths):
                if i < len(channels):
                    channel = channels[i]
                    self.tree_data["file_paths"][dataset_name][channel] = path
        else:
            # Dropped on channel item - assign files starting from this channel
            dataset_item = target_item.parent()
            dataset_name = dataset_item.text(0)
            target_channel = target_item.text(1)

            channels = self.tree_data["channels"]
            try:
                start_idx = channels.index(target_channel)
            except ValueError:
                return

            for i, path in enumerate(file_paths):
                channel_idx = start_idx + i
                if channel_idx < len(channels):
                    channel = channels[channel_idx]
                    self.tree_data["file_paths"][dataset_name][channel] = path

        self._populate_tree_from_data()
        self._log_workflow_config_event(
            "tree.drop", n_added=len(file_paths), paths=list(file_paths)
        )

    def _on_file_moved_tree(self, source_item, target_item):
        """Handle file moved between channels within the tree."""
        if not source_item or not target_item:
            return

        # Both should be channel items (have parents)
        if source_item.parent() is None or target_item.parent() is None:
            return

        source_dataset = source_item.parent().text(0)
        source_channel = source_item.text(1)
        source_path = source_item.text(2)

        target_dataset = target_item.parent().text(0)
        target_channel = target_item.text(1)

        # Move the file path
        if source_path:
            # Clear source
            self.tree_data["file_paths"][source_dataset][source_channel] = ""
            # Set target
            self.tree_data["file_paths"][target_dataset][
                target_channel
            ] = source_path
            self._populate_tree_from_data()
            self._log_workflow_config_event(
                "tree.move_file",
                source=(source_dataset, source_channel),
                target=(target_dataset, target_channel),
                path=source_path,
            )

    def _update_validation_display(self):
        """Update visual indicators for missing file paths."""
        current_tree = self._get_current_tree_widget()
        if not current_tree:
            return

        # setForeground emits itemChanged. Without blocking, these purely
        # cosmetic colour updates re-enter _on_tree_item_changed (e.g. the
        # column-1 path calls _rename_channel -> _populate_tree_from_data ->
        # clear()), deleting the items this loop is still iterating over.
        current_tree.blockSignals(True)
        try:
            root = current_tree.invisibleRootItem()

            for dataset_idx in range(root.childCount()):
                dataset_item = root.child(dataset_idx)

                for channel_idx in range(dataset_item.childCount()):
                    channel_item = dataset_item.child(channel_idx)
                    file_path = channel_item.text(2)

                    # Red text if empty, black otherwise
                    color = (
                        QtGui.QColor("red")
                        if not file_path.strip()
                        else QtGui.QColor("black")
                    )

                    for col in range(channel_item.columnCount()):
                        channel_item.setForeground(col, color)
        finally:
            current_tree.blockSignals(False)

    def _simple_to_tree(self):
        """Convert simple table to tree format using {dataset}_{channel} naming."""
        table_data = {}

        for row in range(self.files_table.rowCount()):
            name_item = self.files_table.item(row, 0)
            path_item = self.files_table.item(row, 1)

            if not name_item or not path_item:
                continue

            name = name_item.text()
            path = path_item.text()

            # Parse using rightmost underscore
            if "_" in name:
                dataset, channel = name.rsplit("_", 1)
            else:
                dataset, channel = name, "default"

            if dataset not in table_data:
                table_data[dataset] = {}
            table_data[dataset][channel] = path

        # Build tree data
        self.tree_data["datasets"] = list(table_data.keys())
        self.tree_data["channels"] = sorted(
            set(ch for ds in table_data.values() for ch in ds.keys())
        )
        self.tree_data["file_paths"] = table_data

        # Ensure all datasets have all channels
        for dataset in self.tree_data["datasets"]:
            for channel in self.tree_data["channels"]:
                if channel not in self.tree_data["file_paths"][dataset]:
                    self.tree_data["file_paths"][dataset][channel] = ""

        self._populate_tree_from_data()

    def _tree_to_simple(self):
        """Convert tree to simple table using {dataset}_{channel} naming."""
        self.files_table.setRowCount(0)

        row = 0
        for dataset in self.tree_data["datasets"]:
            for channel in self.tree_data["channels"]:
                file_path = self.tree_data["file_paths"][dataset].get(
                    channel, ""
                )
                name = f"{dataset}_{channel}"

                self.files_table.insertRow(row)
                self.files_table.setItem(
                    row, 0, QtWidgets.QTableWidgetItem(name)
                )
                self.files_table.setItem(
                    row, 1, QtWidgets.QTableWidgetItem(file_path)
                )
                row += 1

    def _validate_tree_data(self):
        """Validate tree data and return list of errors."""
        errors = []

        for dataset in self.tree_data["datasets"]:
            for channel in self.tree_data["channels"]:
                path = self.tree_data["file_paths"][dataset].get(channel, "")

                if not path.strip():
                    errors.append(f"Missing path: {dataset}_{channel}")
                # elif not os.path.exists(path):
                #     errors.append(f"File not found: {path} ({dataset}_{channel})")

        return errors

    # marker comment emitted into a generated "no input files" workflow
    # script, used to restore the combo box when the script is loaded.
    _NOFILES_MARKER = "# run workflow once without input files"

    def _on_files_mode_changed(self, _index):
        """Handle the input-files mode combo box being changed."""
        self._apply_files_mode_state()

    def _apply_files_mode_state(self):
        """Enable the explicit file table/buttons only in 'Specify input
        files' mode (combo index 0).

        Only relevant for Single Workflow - the combo box is hidden for
        the tree-based workflow types.
        """
        if self.workflow_type.currentIndex() != 0:
            return
        explicit = self.files_mode_combo.currentIndex() == 0
        self.files_table.setEnabled(explicit)
        for name in (
            "add_files_button",
            "remove_files_button",
            "clear_files_button",
        ):
            btn = getattr(self, name, None)
            if btn is not None:
                try:
                    btn.setEnabled(explicit)
                except RuntimeError:
                    pass

    def _apply_files_mode_from_source(self, source_text):
        """Restore the input-files mode combo box from a loaded workflow
        script.

        An auto-detect script calls find_dnapaint_raw at run time; a
        no-files script carries the _NOFILES_MARKER comment. Both modes
        are Single-Workflow only, so their presence also pins the
        workflow type to Single Workflow. Must be called after the
        workflow type has been set by the loader.
        """
        if "find_dnapaint_raw" in source_text:
            mode = 1  # Auto-detect input files
        elif self._NOFILES_MARKER in source_text:
            mode = 2  # No input files
        else:
            mode = 0  # Specify input files
        if mode != 0 and self.workflow_type.currentIndex() != 0:
            self.workflow_type.setCurrentIndex(0)
        self.files_mode_combo.setCurrentIndex(mode)
        self._apply_files_mode_state()

    def _lay_out_file_buttons(self, buttons, columns):
        """Clear the file-buttons grid and lay ``buttons`` out, wrapping.

        Buttons fill left-to-right, top-to-bottom at ``columns`` per row, so a
        long list wraps onto several rows instead of being squeezed into one
        unreadably narrow row.
        """
        while self.file_buttons_layout.count():
            item = self.file_buttons_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for idx, button in enumerate(buttons):
            self.file_buttons_layout.addWidget(
                button, idx // columns, idx % columns
            )

    def _update_file_buttons(self, workflow_type_index):
        """Update button layout based on workflow type."""
        self.find_files_button = QtWidgets.QPushButton("Find in folder")
        self.find_files_button.clicked.connect(self.find_dataset_files)

        if workflow_type_index == 0:  # Single Workflow
            self.add_files_button = QtWidgets.QPushButton("Add files")
            self.add_files_button.clicked.connect(self.add_files)
            self.remove_files_button = QtWidgets.QPushButton("Remove selected")
            self.remove_files_button.clicked.connect(
                self.remove_selected_files
            )
            self.clear_files_button = QtWidgets.QPushButton("Clear list")
            self.clear_files_button.clicked.connect(self.clear_file_list)

            # Few buttons: a single row is readable.
            self._lay_out_file_buttons(
                [
                    self.find_files_button,
                    self.add_files_button,
                    self.remove_files_button,
                    self.clear_files_button,
                ],
                columns=4,
            )

            # Buttons were just recreated - re-apply the files-mode state
            self._apply_files_mode_state()

        else:  # Aggregation or Investigation
            self.add_dataset_button = QtWidgets.QPushButton("Add Dataset")
            self.add_dataset_button.clicked.connect(self.add_dataset)
            self.add_channel_button = QtWidgets.QPushButton("Add Channel")
            self.add_channel_button.clicked.connect(self.add_channel)
            self.rename_dataset_button = QtWidgets.QPushButton(
                "Rename Dataset"
            )
            self.rename_dataset_button.clicked.connect(self.rename_dataset)
            self.rename_channel_button = QtWidgets.QPushButton(
                "Rename Channel"
            )
            self.rename_channel_button.clicked.connect(self.rename_channel)
            self.remove_dataset_button = QtWidgets.QPushButton(
                "Remove Dataset"
            )
            self.remove_dataset_button.clicked.connect(self.remove_dataset)
            self.remove_channel_button = QtWidgets.QPushButton(
                "Remove Channel"
            )
            self.remove_channel_button.clicked.connect(self.remove_channel)
            self.tile_params_button = QtWidgets.QPushButton(
                "Per-Channel Params…"
            )
            self.tile_params_button.setToolTip(
                "Declare parameters that differ between channels (e.g. a "
                "per-channel cluster min_locs) and edit their values."
            )
            self.tile_params_button.clicked.connect(self.manage_tile_params)
            self.clear_tree_button = QtWidgets.QPushButton("Clear")
            self.clear_tree_button.clicked.connect(self.clear_tree)

            # Wrap to 3 columns (row-major) so labels stay readable. One
            # coherent row per group: utilities, then all dataset actions,
            # then all channel actions (add/rename/remove in each).
            self._lay_out_file_buttons(
                [
                    # row 1: utilities
                    self.find_files_button,
                    self.tile_params_button,
                    self.clear_tree_button,
                    # row 2: dataset actions
                    self.add_dataset_button,
                    self.rename_dataset_button,
                    self.remove_dataset_button,
                    # row 3: channel actions
                    self.add_channel_button,
                    self.rename_channel_button,
                    self.remove_channel_button,
                ],
                columns=3,
            )

    def manage_tile_params(self):
        """Open the per-channel / per-cell tile-parameter editor."""
        dialog = TileParametersDialog(self, parent=self)
        dialog.exec()
        # Values may have changed; refresh validation/tree visuals.
        self._populate_tree_from_data()

    def find_dataset_files(self):
        """Find dataset files (.tif, .ome.tif, .nd2) in a selected folder."""
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Data Folder",
            "",
        )
        if folder:
            from picasso_workflow.metaworkflow import find_dnapaint_raw

            datasets, _ = find_dnapaint_raw(folder)
            if datasets:
                workflow_type_index = self.workflow_type.currentIndex()
                if workflow_type_index == 0:
                    # Single workflow
                    for key, paths in datasets.items():
                        row = self.files_table.rowCount()
                        self.files_table.insertRow(row)
                        self.files_table.setItem(
                            row, 0, QtWidgets.QTableWidgetItem(key)
                        )
                        if isinstance(paths, list):
                            if len(paths) == 1:
                                self.files_table.setItem(
                                    row,
                                    1,
                                    QtWidgets.QTableWidgetItem(paths[0]),
                                )
                            else:
                                self.files_table.setItem(
                                    row,
                                    1,
                                    QtWidgets.QTableWidgetItem(repr(paths)),
                                )
                        else:
                            self.files_table.setItem(
                                row, 1, QtWidgets.QTableWidgetItem(paths)
                            )
                else:
                    # Aggregation / Investigation workflow
                    if not self.tree_data.get("channels"):
                        self.tree_data["channels"] = ["ch1"]

                    for key, paths in datasets.items():
                        # Ensure unique key
                        unique_key = key
                        counter = 1
                        while unique_key in self.tree_data.get("datasets", []):
                            unique_key = f"{key}_{counter}"
                            counter += 1

                        if "datasets" not in self.tree_data:
                            self.tree_data["datasets"] = []
                        if "conditions" not in self.tree_data:
                            self.tree_data["conditions"] = {}
                        if "file_paths" not in self.tree_data:
                            self.tree_data["file_paths"] = {}

                        self.tree_data["datasets"].append(unique_key)
                        self.tree_data["conditions"][unique_key] = ""
                        self.tree_data["file_paths"][unique_key] = {}

                        # Assign to the first channel
                        target_channel = self.tree_data["channels"][0]

                        if isinstance(paths, list):
                            if len(paths) == 1:
                                self.tree_data["file_paths"][unique_key][
                                    target_channel
                                ] = paths[0]
                            else:
                                self.tree_data["file_paths"][unique_key][
                                    target_channel
                                ] = repr(paths)
                        else:
                            self.tree_data["file_paths"][unique_key][
                                target_channel
                            ] = paths

                    self._populate_tree_from_data()
            else:
                QtWidgets.QMessageBox.information(
                    self,
                    "No files found",
                    f"Could not find any supported dataset files in {folder}",
                )

    def _set_widgets_enabled(self, enabled):
        """Enable or disable file and module widgets based on results folder selection."""
        self.workflow_type.setEnabled(enabled)
        # Files box widgets
        self.files_mode_combo.setEnabled(enabled)
        try:
            self.add_files_button.setEnabled(enabled)
            self.remove_files_button.setEnabled(enabled)
            self.clear_files_button.setEnabled(enabled)
            # self.files_table.setEnabled(enabled)
        except RuntimeError:
            # we're not in Single Workflow mode
            pass

        # Modules box widgets
        self.current_module.setEnabled(enabled)
        self.workflow_tabs.setEnabled(enabled)
        self.workflow_buttons_widget.setEnabled(enabled)

        # runing config
        self.run_tabs.setEnabled(enabled)

        # Keep the explicit file table disabled in non-explicit modes
        if enabled:
            self._apply_files_mode_state()

    # ------------------------------------------------------------------
    # Workflow-configuration logging helpers
    # ------------------------------------------------------------------
    # These produce a compact, structured snapshot of the parts of the GUI
    # state that get baked into the generated start_workflow.py script:
    # the input-files configuration (explicit table or tree, depending on
    # workflow type) and the module list with their parameter dicts.
    # Every user-driven mutation of either side calls
    # ``_log_workflow_config_event`` so the logfile holds an audit trail of
    # how the configuration evolved before submission.
    def _files_config_snapshot(self):
        """Return a dict describing the current input-files configuration.

        Schema:
            workflow_type: "Single" | "Aggregation" | "Investigation"
            files_mode:    "explicit" | "auto_detect" | "no_input_files"
                           (only meaningful for Single Workflow)
            files:         list[{name, path}]                (Single)
                           list[{dataset, channel, path, condition?}] (Tree)
        """
        try:
            workflow_type_index = self.workflow_type.currentIndex()
        except AttributeError:
            # Called before UI fully constructed; just return what we can.
            workflow_type_index = 0
        type_name = {0: "Single", 1: "Aggregation", 2: "Investigation"}.get(
            workflow_type_index, f"unknown({workflow_type_index})"
        )

        snapshot = {"workflow_type": type_name}

        if workflow_type_index == 0:
            try:
                mode_index = self.files_mode_combo.currentIndex()
            except AttributeError:
                mode_index = 0
            snapshot["files_mode"] = {
                0: "explicit",
                1: "auto_detect",
                2: "no_input_files",
            }.get(mode_index, f"unknown({mode_index})")
            files = []
            if hasattr(self, "files_table"):
                for row in range(self.files_table.rowCount()):
                    name_item = self.files_table.item(row, 0)
                    path_item = self.files_table.item(row, 1)
                    files.append(
                        {
                            "name": name_item.text() if name_item else "",
                            "path": path_item.text() if path_item else "",
                        }
                    )
            snapshot["files"] = files
        else:
            tree = getattr(self, "tree_data", None) or {}
            datasets = list(tree.get("datasets", []))
            channels = list(tree.get("channels", []))
            file_paths = tree.get("file_paths", {}) or {}
            conditions = tree.get("conditions", {}) or {}
            entries = []
            for ds in datasets:
                for ch in channels:
                    entry = {
                        "dataset": ds,
                        "channel": ch,
                        "path": file_paths.get(ds, {}).get(ch, ""),
                    }
                    if workflow_type_index == 2:
                        entry["condition"] = conditions.get(ds, "")
                    entries.append(entry)
            snapshot["datasets"] = datasets
            snapshot["channels"] = channels
            snapshot["files"] = entries
        return snapshot

    @staticmethod
    def _yaml_safe(value):
        """Recursively convert tuples to lists so the structure can be
        serialized with yaml.safe_dump (which has no Python-tuple
        representer). Module parameters often hold command tuples like
        ``('$map', 'filepath')`` that would otherwise raise."""
        if isinstance(value, dict):
            return {k: Window._yaml_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [Window._yaml_safe(v) for v in value]
        return value

    def _modules_config_snapshot(self):
        """Return a dict with the current single and aggregation modules.

        Module entries are ``[name, params_dict]`` so the logged output
        stays a single line per module after yaml.safe_dump.
        """
        return {
            "single_workflow_modules": [
                [name, Window._yaml_safe(params)]
                for name, params in getattr(
                    self, "single_workflow_modules", []
                )
            ],
            "aggregation_workflow_modules": [
                [name, Window._yaml_safe(params)]
                for name, params in getattr(
                    self, "aggregation_workflow_modules", []
                )
            ],
        }

    def _log_workflow_config_event(self, event, **details):
        """Log a workflow-configuration mutation.

        The one-line INFO message names the event and includes a few
        compact stats; the DEBUG follow-ups dump the full files + modules
        snapshots so the logfile can be replayed to reconstruct any state.
        """
        try:
            files_snapshot = self._files_config_snapshot()
        except Exception as exc:  # pragma: no cover - defensive
            files_snapshot = {"error": repr(exc)}
        try:
            modules_snapshot = self._modules_config_snapshot()
        except Exception as exc:  # pragma: no cover - defensive
            modules_snapshot = {"error": repr(exc)}

        n_files = (
            len(files_snapshot.get("files", []))
            if isinstance(files_snapshot, dict)
            else "?"
        )
        n_sgl = len(modules_snapshot.get("single_workflow_modules", []))
        n_agg = len(modules_snapshot.get("aggregation_workflow_modules", []))
        detail_str = (
            " | " + ", ".join(f"{k}={v!r}" for k, v in details.items())
            if details
            else ""
        )
        logger.info(
            f"workflow-config: {event} "
            f"[type={files_snapshot.get('workflow_type', '?')}, "
            f"files={n_files}, sgl_modules={n_sgl}, "
            f"agg_modules={n_agg}]"
            f"{detail_str}"
        )
        logger.debug(
            "workflow-config files snapshot:\n"
            + yaml.safe_dump(files_snapshot, sort_keys=False)
        )
        logger.debug(
            "workflow-config modules snapshot:\n"
            + yaml.safe_dump(modules_snapshot, sort_keys=False)
        )

    def add_files(self):
        """Add a new row to the table below the selected row or at the end."""
        # Determine insertion position
        selected_indexes = self.files_table.selectionModel().selectedIndexes()
        if selected_indexes:
            # Get the maximum row number from selected cells and insert below it
            max_selected_row = max(index.row() for index in selected_indexes)
            insert_position = max_selected_row + 1
        else:
            # No selection, insert at the end
            insert_position = self.files_table.rowCount()

        # Insert new row
        self.files_table.insertRow(insert_position)

        # Add empty items to the new row
        self.files_table.setItem(
            insert_position, 0, QtWidgets.QTableWidgetItem("")
        )
        self.files_table.setItem(
            insert_position, 1, QtWidgets.QTableWidgetItem("")
        )
        self._log_workflow_config_event(
            "files_table.add_row", row=insert_position
        )

    def remove_selected_files(self):
        """Remove the selected row(s) from the table based on any selected cells."""
        selected_indexes = self.files_table.selectionModel().selectedIndexes()
        if not selected_indexes:
            return
        # Get unique row numbers from selected cells
        selected_row_numbers = sorted(
            set(index.row() for index in selected_indexes), reverse=True
        )
        # Remove rows in reverse order to avoid index shifting issues
        for row in selected_row_numbers:
            self.files_table.removeRow(row)
        self._log_workflow_config_event(
            "files_table.remove_rows", removed_rows=selected_row_numbers
        )

    def clear_file_list(self):
        """Clear all rows from the table."""
        if self.files_table.rowCount() == 0:
            return

        reply = QtWidgets.QMessageBox.question(
            self,
            "Clear list",
            "Remove all files from the list?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        self.files_table.setRowCount(0)
        self._log_workflow_config_event("files_table.clear")

    # -- update-available banner -------------------------------------------

    def _build_update_banner(self):
        """Return the (initially hidden) "new version available" banner."""
        banner = QtWidgets.QFrame()
        banner.setStyleSheet(
            "QFrame { background: #fff8e1; border: 1px solid #f0c000; "
            "border-radius: 4px; }"
        )
        banner.setVisible(False)
        row = QtWidgets.QHBoxLayout(banner)
        row.setContentsMargins(8, 4, 8, 4)

        self._update_banner_label = QtWidgets.QLabel()
        self._update_banner_label.setTextFormat(Qt.TextFormat.RichText)
        self._update_banner_label.setOpenExternalLinks(True)
        self._update_banner_label.setStyleSheet("border: none;")
        row.addWidget(self._update_banner_label, 1)

        # Shown only for a one-click-installer (bundled) install: pip-upgrade
        # this env in place instead of re-downloading/uninstalling. Revealed in
        # _on_update_check_result.
        self._update_now_button = QtWidgets.QPushButton("Update now")
        self._update_now_button.setToolTip(
            "Download and install the latest version into this app's "
            "environment. You'll be asked to restart to finish applying it."
        )
        self._update_now_button.setStyleSheet("border: none;")
        self._update_now_button.setVisible(False)
        self._update_now_button.clicked.connect(self._start_self_update)
        row.addWidget(self._update_now_button, 0)

        dismiss = QtWidgets.QPushButton("Dismiss")
        dismiss.setStyleSheet("border: none;")
        dismiss.clicked.connect(lambda: banner.setVisible(False))
        row.addWidget(dismiss, 0)
        return banner

    def _report_prior_update_outcome(self):
        """Surface the detached self-updater's result from the last run, once.

        The updater (spawned when the app closed for an in-place update) writes
        its outcome to ``update.log`` *after* this app has exited, so there is
        no in-session feedback -- report it on the next launch. ``OK`` is a
        quiet info; ``FAILED`` / ``SKIPPED`` show the reason (e.g. a permission
        or network error) so a silent no-op becomes a diagnosable message. The
        log is consumed (deleted) so it is shown exactly once.
        """
        try:
            from picasso_workflow import self_update

            outcome = self_update.read_update_outcome()
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"Could not read the update outcome: {e}")
            return
        if not outcome:
            return
        status, detail = outcome
        if not status:
            # Empty/truncated log (updater killed before writing a status
            # line) -- say nothing rather than a spurious "Update failed".
            return
        if status == "OK":
            self._update_message_box(
                "Update installed",
                "picasso-workflow was updated successfully.",
            )
            return
        import html as _html

        reason = (
            _html.escape(detail) if detail else "No details were recorded."
        )
        title = (
            "Update not applied" if status == "SKIPPED" else "Update failed"
        )
        self._update_message_box(
            title,
            "The last in-app update did not complete:<br><br>"
            f"<pre>{reason}</pre>",
            warning=True,
        )

    def _start_update_check(self):
        """Kick off the GitHub release check on a background thread.

        Skipped in headless/test runs (``QT_QPA_PLATFORM=offscreen``), when the
        user opts out via ``PICASSO_WORKFLOW_NO_UPDATE_CHECK`` (a network thread
        spun up during construction would otherwise be torn down while still
        blocked on the socket -- QThread "destroyed while running" abort), and
        when the ``ShowUpdateBanner`` config is disabled. The manual Help >
        "Check for updates" action is unaffected.
        """
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen" or os.environ.get(
            "PICASSO_WORKFLOW_NO_UPDATE_CHECK"
        ):
            return
        # Config opt-out: an all-users install can hide the in-app update
        # banner/"Update now" from non-admin users (who can't apply it anyway)
        # by setting ShowUpdateBanner: false; an admin can re-enable it in a
        # per-user config override.
        if not CONFIG.get("ShowUpdateBanner", True):
            return
        try:
            worker = _UpdateCheckWorker(__GUIVERSION__)
            thread = QtCore.QThread(self)
            worker.moveToThread(thread)
            # Keep the worker alive for the thread's lifetime; otherwise PyQt
            # may garbage-collect it before ``started`` fires (see doctor_tab).
            thread._pw_worker = worker
            thread.started.connect(worker.run)
            worker.finished.connect(self._on_update_check_result)
            worker.finished.connect(thread.quit)
            worker.finished.connect(worker.deleteLater)
            thread.finished.connect(thread.deleteLater)
            thread.finished.connect(self._forget_update_thread)
            self._update_thread = thread
            # aboutToQuit->_stop_update_thread is connected once in __init__.
            thread.start()
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"Could not start the update check: {e}")

    def _on_update_check_result(self, info):
        """Reveal the banner if ``info`` is an UpdateInfo, else do nothing."""
        if info is None:
            return
        try:
            from picasso_workflow.update_check import windows_upgrade_note

            note = windows_upgrade_note()
            hint = f"<br><small>{note}</small>" if note else ""
            self._update_banner_label.setText(
                f"A new version of picasso-workflow "
                f"(<b>{info.latest}</b>) is available &mdash; "
                f'<a href="{info.url}">download it here</a>.{hint}'
            )
            from picasso_workflow import self_update

            self._update_now_button.setVisible(
                self_update.is_bundled_install()
            )
            self.update_banner.setVisible(True)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"Could not show the update banner: {e}")

    def _check_for_updates(self):
        """Help menu: on-demand GitHub release check -> result dialog.

        Reuses the startup check's thread slot + lifecycle
        (``_forget_update_thread`` / ``_stop_update_thread`` / ``closeEvent``);
        the re-entry guard means it no-ops while the startup check (or a prior
        manual one) is still running. Routes to a dialog instead of the banner.
        """
        if getattr(self, "_update_thread", None) is not None:
            return
        try:
            worker = _ReleaseCheckWorker(__GUIVERSION__)
            thread = QtCore.QThread(self)
            worker.moveToThread(thread)
            thread._pw_worker = worker
            thread.started.connect(worker.run)
            worker.finished.connect(self._on_manual_update_result)
            worker.finished.connect(thread.quit)
            worker.finished.connect(worker.deleteLater)
            thread.finished.connect(thread.deleteLater)
            thread.finished.connect(self._forget_update_thread)
            self._update_thread = thread
            # aboutToQuit->_stop_update_thread is connected once in __init__.
            thread.start()
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"Could not start the update check: {e}")

    def _on_manual_update_result(self, result):
        """Report the on-demand check's outcome (newer / current / error)."""
        from picasso_workflow.update_check import (
            RELEASES_PAGE_URL,
            UpdateInfo,
            windows_upgrade_note,
        )

        try:
            if result.status == "update":
                # Also raise the passive banner, for consistency with startup.
                self._on_update_check_result(
                    UpdateInfo(result.latest, result.url)
                )
                note = windows_upgrade_note()
                hint = f"<br><br>{note}" if note else ""
                self._update_message_box(
                    "Update available",
                    "A newer version of picasso-workflow is available."
                    f"<br><br>Installed: <b>{result.current}</b><br>"
                    f"Latest: <b>{result.latest}</b><br><br>"
                    f'Download it from <a href="{result.url}">the releases '
                    f"page</a>.{hint}",
                )
            elif result.status == "current":
                QtWidgets.QMessageBox.information(
                    self,
                    "Check for updates",
                    "picasso-workflow is up to date "
                    f"(version {result.current}).",
                )
            else:  # "error"
                detail = f":<br><br>{result.error}" if result.error else "."
                self._update_message_box(
                    "Check for updates",
                    f"Could not check for updates{detail}<br><br>"
                    f'See <a href="{RELEASES_PAGE_URL}">the releases '
                    "page</a>.",
                    warning=True,
                )
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"Could not show the update result: {e}")

    def _start_self_update(self):
        """Prepare an in-place update of this bundled install (off-thread).

        Only reachable from the banner's "Update now" button, which is shown
        only for a one-click-installer env. Launches a detached updater that
        installs the new version *after* this app closes (its loaded Qt/numpy
        DLLs can't be overwritten while it runs). Reuses the update-thread slot
        / shutdown-join lifecycle; no-ops if an update check is still running.
        """
        if getattr(self, "_update_thread", None) is not None:
            return
        self._update_now_button.setEnabled(False)
        self._update_now_button.setText("Checking…")
        try:
            worker = _SelfUpdateWorker()
            thread = QtCore.QThread(self)
            worker.moveToThread(thread)
            thread._pw_worker = worker
            thread.started.connect(worker.run)
            worker.finished.connect(self._on_self_update_result)
            worker.finished.connect(thread.quit)
            worker.finished.connect(worker.deleteLater)
            thread.finished.connect(thread.deleteLater)
            thread.finished.connect(self._forget_update_thread)
            self._update_thread = thread
            self._self_update_pending = True
            thread.start()
            # Watchdog: urllib's socket timeout does NOT cover DNS resolution,
            # so a broken network / firewall can leave the release fetch (and
            # thus "Checking…") hung well past the 15 s request timeout. Recover
            # the UI after 20 s regardless of what the worker is doing.
            QtCore.QTimer.singleShot(20000, self._self_update_check_timed_out)
        except Exception as e:  # pragma: no cover - defensive
            self._self_update_pending = False
            self._update_now_button.setEnabled(True)
            self._update_now_button.setText("Update now")
            logger.debug(f"Could not start the self-update: {e}")

    def _self_update_check_timed_out(self):
        """Recover the UI if the update check didn't report back in ~20 s.

        The worker thread may still be blocked in a stalled network call; it is
        left to unwind on its own (its result is ignored via the pending flag).
        """
        if not self._self_update_pending:
            return  # the worker already reported
        self._self_update_pending = False
        self._update_now_button.setEnabled(True)
        self._update_now_button.setText("Update now")
        from picasso_workflow.update_check import RELEASES_PAGE_URL

        self._update_message_box(
            "Update check timed out",
            "Couldn't reach GitHub to check for the update (network or "
            "firewall). Try again, or download the installer directly and "
            f'reinstall:<br><a href="{RELEASES_PAGE_URL}">'
            f"{RELEASES_PAGE_URL}</a>",
            warning=True,
        )

    def _on_self_update_result(self, ok, wheel_url):
        """On success (``wheel_url``), confirm closing, then arm the detached
        updater -- NOT before, so declining leaves nothing running. The app is
        not auto-restarted; the updater waits for it to exit, installs, and the
        user reopens manually.
        """
        if not self._self_update_pending:
            return  # a watchdog timeout already handled this attempt
        self._self_update_pending = False
        self._update_now_button.setEnabled(True)
        self._update_now_button.setText("Update now")
        if not ok:
            import html as _html

            self._update_message_box(
                "Update failed", _html.escape(wheel_url), warning=True
            )
            return
        import os

        from picasso_workflow import self_update

        # An all-users install (program files under C:\ProgramData) is read-only
        # for the user's default token -- even an admin runs unelevated under
        # UAC -- so the in-place pip upgrade must run ELEVATED or it silently
        # fails. Decide here so the confirm dialog can warn about the UAC prompt.
        elevate = not self_update.install_dir_writable()
        extra = (
            " Windows will ask for administrator permission to update (this "
            "copy is installed for all users)."
            if elevate
            else ""
        )
        reply = QtWidgets.QMessageBox.question(
            self,
            "Update ready",
            "A new version is ready. It installs in the background once you "
            "close picasso-workflow (it can't replace files while the app is "
            "running); reopen it when done." + extra + "\n\nClose now to "
            "install?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return  # nothing armed -- the user can click Update now again
        try:
            self_update.spawn_detached_updater(
                wheel_url, parent_pid=os.getpid(), elevate=elevate
            )
        except Exception as e:
            # Elevation declined/failed (UAC cancelled): keep the app open and
            # say so, rather than closing into a no-op.
            logger.debug(f"Could not start the updater: {e}")
            self._update_message_box(
                "Update not started",
                "The update needs administrator permission, which was "
                "declined or unavailable, so nothing was changed.",
                warning=True,
            )
            return
        self.update_banner.setVisible(False)
        self.close()

    def _update_message_box(self, title, html, warning=False):
        """A rich-text message box whose ``<a href>`` links open in a browser.

        QMessageBox renders rich text but its labels don't follow external
        links by default -- enable it so the releases link is clickable.
        """
        box = QtWidgets.QMessageBox(self)
        box.setIcon(
            QtWidgets.QMessageBox.Icon.Warning
            if warning
            else QtWidgets.QMessageBox.Icon.Information
        )
        box.setWindowTitle(title)
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(html)
        for label in box.findChildren(QtWidgets.QLabel):
            label.setOpenExternalLinks(True)
        box.exec()

    def _forget_update_thread(self):
        self._update_thread = None

    def _stop_update_thread(self):
        """Quit/join the update-check thread on shutdown (destroying a live
        QThread aborts the process).

        Clears the reference first so closeEvent and aboutToQuit (which both
        call this) can't double-join, and tolerates the thread's C++ object
        already being torn down after normal completion.
        """
        thread = getattr(self, "_update_thread", None)
        self._update_thread = None
        if thread is None:
            return
        try:
            thread.quit()
            thread.wait()
        except RuntimeError:
            # The QThread already finished and was deleteLater'd -- nothing to
            # join.
            pass

    def closeEvent(self, event):
        """Join background threads before the window is destroyed."""
        self._stop_update_thread()
        self._stop_cluster_image_thread()
        super().closeEvent(event)

    # -- getting-started onboarding ----------------------------------------

    def _maybe_show_getting_started(self):
        """Show the onboarding guide on first launch only (fail-soft)."""
        # Skip in headless/test runs so the modal dialog can't hang the suite.
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return
        try:
            if GettingStartedDialog.marker_path().exists():
                return
        except Exception:
            return
        self._show_getting_started()

    def _show_getting_started(self):
        try:
            GettingStartedDialog(self).exec()
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"Getting Started dialog failed: {e}")
            return
        # Pick up a config the user just created/edited without a restart.
        self._reload_config_into_ui()

    def _reload_config_into_ui(self):
        """Re-read the config files and refresh config-driven widgets."""
        try:
            from picasso_workflow import reload_config

            reload_config()
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"Could not reload config: {e}")
            return
        self._refresh_template_combo()

    def _refresh_template_combo(self):
        """Repopulate the template dropdown from the (reloaded) CONFIG."""
        combo = getattr(self, "workflow_template_combo", None)
        if combo is None:
            return
        current = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("")
        for template in (CONFIG.get("Templates") or {}).keys():
            combo.addItem(template)
        idx = combo.findText(current)
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.blockSignals(False)

    def _scroll_wrap(self, widget):
        """Wrap a tab's content in a vertical scroll area.

        Lets the main window shrink below the content's natural height, so the
        whole GUI fits a small / remote-desktop screen and the lower controls
        stay reachable by scrolling instead of the tall content forcing an
        over-tall window. The inner widget keeps the viewport width (no
        horizontal scroll for normal layouts).
        """
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        scroll.setWidget(widget)
        return scroll

    def _on_main_tab_changed(self, index):
        """Refresh the Render / Doctor tabs when they are shown."""
        widget = self.tabs.widget(index)
        if widget is getattr(self, "render_tab", None):
            try:
                self.render_tab.refresh()
            except Exception as e:
                logger.debug(f"Could not refresh the Render tab: {e}")
        elif widget is getattr(self, "doctor_tab", None):
            try:
                self.doctor_tab.refresh()
            except Exception as e:
                logger.debug(f"Could not refresh the Doctor tab: {e}")
        # Switching to the Run tab makes the cluster sub-tab visible without a
        # sub-tab change, so catch the one-shot image auto-populate here too.
        self._maybe_autolist_cluster_images()

    # ------------------------------------------------------------------
    # Results tab: HTML report viewer
    # ------------------------------------------------------------------
    def _build_results_tab(self, results_tab):
        """Populate the Results tab with the HTML report viewer.

        Lets the user pick a run's result folder, (re)generate its local
        HTML report from the saved state and view it embedded (or open it in
        a browser), plus a per-module status overview.
        """
        layout = results_tab.layout()

        intro = QtWidgets.QLabel(
            "Pick a run found under the results folder to (re)generate and "
            "view its local HTML report."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        run_row = QtWidgets.QHBoxLayout()
        run_row.addWidget(QtWidgets.QLabel("Run:"))
        self.run_combo = QtWidgets.QComboBox()
        self.run_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.run_combo.setToolTip(
            "Runs (subfolders of the results folder) that contain a saved "
            "workflow state."
        )
        run_row.addWidget(self.run_combo, 1)
        rescan_button = QtWidgets.QPushButton("Rescan")
        rescan_button.setToolTip("Rescan the results folder for runs.")
        rescan_button.clicked.connect(self._results_scan_runs)
        run_row.addWidget(rescan_button)
        layout.addLayout(run_row)

        button_row = QtWidgets.QHBoxLayout()
        generate_button = QtWidgets.QPushButton(
            "Generate / Refresh HTML report"
        )
        generate_button.clicked.connect(self._results_refresh)
        button_row.addWidget(generate_button)
        open_button = QtWidgets.QPushButton("Open in browser")
        open_button.clicked.connect(self._results_open_in_browser)
        button_row.addWidget(open_button)
        button_row.addStretch(1)
        layout.addLayout(button_row)

        self.report_status = QtWidgets.QTreeWidget()
        self.report_status.setHeaderLabels(
            ["Module", "Status", "Duration [s]"]
        )
        self.report_status.setRootIsDecorated(False)
        self.report_status.setMaximumHeight(180)
        layout.addWidget(self.report_status)

        self.report_view, self._report_view_is_web = self._make_report_view()
        layout.addWidget(self.report_view, 1)
        self._report_path = None

        # populate the run list from the currently configured results folder
        self._results_scan_runs()

    @staticmethod
    def _run_kind(folder):
        """Return 'aggregation', 'single' or None for a candidate folder."""
        if os.path.isfile(
            os.path.join(folder, "AggregationWorkflowRunner.yaml")
        ):
            return "aggregation"
        if os.path.isfile(os.path.join(folder, "WorkflowRunner.yaml")):
            return "single"
        return None

    def _find_runs(self, base, maxdepth=4):
        """Find run folders at or below ``base`` (bounded, depth-first).

        A run folder is one holding a saved workflow state. The search
        descends through intermediate folders (e.g. an ``AnalysisResults-*``
        wrapper) but does not descend into a run once found -- so an
        aggregation run is listed without flooding the list with its module
        subfolders or per-dataset children (those are reachable from the
        aggregation report's links).
        """
        skip = {"assets", "__pycache__", "logs", ".git", ".ipynb_checkpoints"}
        runs = []

        def walk(folder, depth):
            try:
                entries = sorted(os.listdir(folder))
            except OSError:
                return
            for name in entries:
                if name in skip:
                    continue
                sub = os.path.join(folder, name)
                if not os.path.isdir(sub):
                    continue
                if self._run_kind(sub):
                    runs.append(sub)  # a run; do not descend into it
                elif depth < maxdepth:
                    walk(sub, depth + 1)

        walk(base, 1)
        return sorted(runs)

    def _results_scan_runs(self):
        """Populate the run dropdown with runs found under the results folder.

        Searches subfolders (recursively, bounded) for saved workflow state,
        so runs nested inside an ``AnalysisResults-*`` wrapper are found too.
        """
        if not hasattr(self, "run_combo"):
            return
        previous = self.run_combo.currentData()
        self.run_combo.clear()
        base = self.results_folder_display.text().strip()
        if not base or not os.path.isdir(base):
            self.run_combo.setEnabled(False)
            return

        runs = self._find_runs(base)
        # Prefer short basenames as labels; fall back to the relative path
        # when basenames would collide.
        basenames = [os.path.basename(r) for r in runs]
        for run in runs:
            name = os.path.basename(run)
            label = (
                name
                if basenames.count(name) == 1
                else os.path.relpath(run, base)
            )
            self.run_combo.addItem(label, userData=run)
        self.run_combo.setEnabled(self.run_combo.count() > 0)
        # restore the previous selection if it is still present
        if previous is not None:
            idx = self.run_combo.findData(previous)
            if idx >= 0:
                self.run_combo.setCurrentIndex(idx)

    def _make_report_view(self):
        """Return ``(view_widget, is_web)`` for the report display.

        Uses an embedded ``QWebEngineView`` when QtWebEngine is available
        (full rendering), otherwise falls back to a ``QTextBrowser`` (basic
        HTML); either way the report can also be opened in a browser.
        """
        try:
            from PyQt6.QtWebEngineWidgets import QWebEngineView

            return QWebEngineView(), True
        except Exception as e:
            logger.debug(f"QtWebEngine unavailable, using QTextBrowser: {e}")
            browser = QtWidgets.QTextBrowser()
            browser.setOpenExternalLinks(True)
            return browser, False

    def _results_refresh(self):
        """(Re)generate the HTML report for the selected run and show it."""
        from picasso_workflow.html_reporter import regenerate_html_report

        folder = self.run_combo.currentData()
        if not folder or not os.path.isdir(folder):
            QtWidgets.QMessageBox.warning(
                self,
                "No run selected",
                "Select a run from the dropdown (set the results folder on "
                "the Workflow Config tab, then Rescan).",
            )
            return
        try:
            path = regenerate_html_report(folder)
        except FileNotFoundError:
            QtWidgets.QMessageBox.warning(
                self,
                "No run state",
                "No WorkflowRunner.yaml or AggregationWorkflowRunner.yaml "
                "found in the selected folder.",
            )
            return
        except Exception as e:
            logger.error(f"Could not generate HTML report: {e}")
            QtWidgets.QMessageBox.critical(
                self, "Report error", f"Could not generate report:\n{e}"
            )
            return

        self._report_path = path
        self._results_load_status(folder)
        self._load_report_into_view(path)

    def _load_report_into_view(self, path):
        """Display the generated report at ``path`` in the embedded view."""
        url = QtCore.QUrl.fromLocalFile(path)
        try:
            if self._report_view_is_web:
                self.report_view.load(url)
            else:
                self.report_view.setSource(url)
        except Exception as e:
            logger.error(f"Could not display report {path}: {e}")

    def _results_open_in_browser(self):
        """Open the last generated report in the system web browser."""
        if self._report_path and os.path.isfile(self._report_path):
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(self._report_path)
            )
        else:
            QtWidgets.QMessageBox.information(
                self, "No report", "Generate a report first."
            )

    def _results_load_status(self, folder):
        """Fill the status tree with per-module (or per-child) status."""
        from picasso_workflow.html_reporter import load_runner_state

        self.report_status.clear()
        agg_yaml = os.path.join(folder, "AggregationWorkflowRunner.yaml")
        sgl_yaml = os.path.join(folder, "WorkflowRunner.yaml")
        try:
            if os.path.isfile(agg_yaml):
                for name in sorted(os.listdir(folder)):
                    child = os.path.join(folder, name)
                    if not os.path.isfile(
                        os.path.join(child, "WorkflowRunner.yaml")
                    ):
                        continue
                    has_report = os.path.isfile(
                        os.path.join(child, "report.html")
                    )
                    QtWidgets.QTreeWidgetItem(
                        self.report_status,
                        [name, "report" if has_report else "-", ""],
                    )
            elif os.path.isfile(sgl_yaml):
                results = load_runner_state(sgl_yaml).get("results") or {}
                for key in sorted(results):
                    res = (
                        results[key] if isinstance(results[key], dict) else {}
                    )
                    ok = res.get("success")
                    status = "OK" if ok else ("FAILED" if ok is False else "?")
                    dur = res.get("duration")
                    dur_txt = (
                        f"{dur:.1f}" if isinstance(dur, (int, float)) else ""
                    )
                    QtWidgets.QTreeWidgetItem(
                        self.report_status, [key, status, dur_txt]
                    )
        except Exception as e:
            logger.debug(f"Could not load run status from {folder}: {e}")

    def select_results_folder(self):
        """Open a folder selection dialog and display the selected folder."""
        current_folder = self.results_folder_display.text()
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Results Folder",
            (
                current_folder
                if current_folder and current_folder != "No folder selected"
                else ""
            ),
        )
        if folder:
            self.results_folder_display.setText(os.path.normpath(folder))
            # Enable widgets when a folder is selected
            self._set_widgets_enabled(True)
            logger.info(f"workflow-config: loading results folder {folder}")

            # Search for YAML files and load file list
            self._load_yaml_file_list(folder)

            # Search for workflow definition and load it
            self._load_workflow_definition(folder)
            self._log_workflow_config_event(
                "results_folder.loaded", source=folder
            )
        else:
            # If dialog was cancelled and no folder is selected, disable widgets
            if not self.results_folder_display.text():
                self._set_widgets_enabled(False)

    def set_results_folder_display(self, folder):
        # Enable widgets when a folder is selected
        self._set_widgets_enabled(True)
        # keep the Results tab's run dropdown in sync with the folder
        self._results_scan_runs()

    def on_results_folder_dropped(self, folder):
        """Handle a folder dragged & dropped onto the results folder field.

        Mirrors select_results_folder so a dropped folder loads its YAML
        file list and workflow definition just like a folder picked via
        the dialog.
        """
        if not folder or not os.path.isdir(folder):
            return
        self._set_widgets_enabled(True)
        logger.info(f"workflow-config: results folder dropped: {folder}")
        self._load_yaml_file_list(folder)
        self._load_workflow_definition(folder)
        self._log_workflow_config_event(
            "results_folder.dropped", source=folder
        )

    def on_template_changed(self, template_name):
        """Load a template, reporting the outcome in the status bar.

        Loading used to be silent: a template folder that didn't exist on this
        machine (e.g. a macOS ``/Volumes`` path in a config migrated to Windows)
        or that held no workflow left the tables empty with no hint why. The
        status bar now says which it is.
        """
        try:
            template_path = (CONFIG.get("Templates") or {})[template_name]
            if template_path[:2] == 'r"' or template_path[:2] == "r'":
                template_path = template_path[2:-1]

            # If path points to a file, use its directory
            if template_path.endswith(".py"):
                template_folder = os.path.dirname(template_path)
            else:
                template_folder = template_path
        except KeyError:
            return

        if not os.path.isdir(template_folder):
            msg = (
                f"Template '{template_name}': folder not found — "
                f"{template_folder}. Check the path in config.yaml "
                "(and Help → Reload settings file after editing)."
            )
            logger.warning(f"workflow-config: {msg}")
            self.statusBar().showMessage(msg, 0)
            return
        logger.info(
            f"workflow-config: loading template '{template_name}' "
            f"from {template_folder}"
        )

        # Search for YAML files and load file list
        self._load_yaml_file_list(template_folder)

        # Search for workflow definition and load it
        self._load_workflow_definition(template_folder)
        self._log_workflow_config_event(
            "template.loaded",
            template=template_name,
            source=template_folder,
        )

        # The folder exists but may hold none of the files a template needs --
        # start_workflow.py (modules + type) or src_loc.yaml / raw_locs_list.yaml
        # (file list). Say so rather than leaving the tables silently empty.
        has_workflow = os.path.exists(
            os.path.join(template_folder, "start_workflow.py")
        )
        has_files = any(
            os.path.exists(os.path.join(template_folder, name))
            for name in ("src_loc.yaml", "raw_locs_list.yaml")
        )
        if not has_workflow and not has_files:
            self.statusBar().showMessage(
                f"Template '{template_name}': nothing to load in "
                f"{template_folder} (no start_workflow.py / src_loc.yaml).",
                0,
            )
        else:
            self.statusBar().showMessage(
                f"Loaded template '{template_name}'.", 6000
            )

    def _load_yaml_file_list(self, folder):
        """Search for YAML files in folder and load file list if found.

        Parameters
        ----------
        folder: Path to the folder to search
        """
        # Search for specific YAML files
        yaml_files = ["src_loc.yaml", "raw_locs_list.yaml"]

        for yaml_file in yaml_files:
            yaml_path = os.path.join(folder, yaml_file)
            if os.path.exists(yaml_path):
                try:
                    # Load YAML file
                    with open(yaml_path, "r") as f:
                        file_dict = yaml.safe_load(f)

                    # Validate that it's a dictionary
                    if isinstance(file_dict, dict):
                        # it may still be a dict with keys #tags and
                        # filepaths and list values or tags to fileptahs dict
                        # as expected here
                        if (
                            "#tags" in file_dict.keys()
                            and "filepath" in file_dict.keys()
                            and isinstance(file_dict["filepath"], list)
                        ):
                            new_dict = {}
                            for k, v in zip(
                                file_dict["#tags"], file_dict["filepath"]
                            ):
                                new_dict[k] = v
                            file_dict = new_dict
                        # Clear existing file list
                        self.files_table.setRowCount(0)

                        # Populate table with YAML content
                        # Key -> Name, Value -> File Path
                        dict_to_table(file_dict, self.files_table)

                        logger.debug(f"Loaded file list from {yaml_file}")
                        self._log_workflow_config_event(
                            "files_table.load_yaml",
                            source=yaml_path,
                        )
                        return  # Stop after loading first matching file
                    else:
                        logger.warning(
                            f"{yaml_file} does not contain a dictionary"
                        )

                except Exception as e:
                    logger.error(f"Error loading {yaml_file}: {e}")
                    QtWidgets.QMessageBox.warning(
                        self,
                        "YAML Load Error",
                        f"Failed to load {yaml_file}:\n{str(e)}",
                    )

        # No YAML files found - this is normal, no action needed
        logger.debug("No src_loc.yaml or raw_locs_list.yaml found in folder")

    def _safe_eval_node(self, node, variables=None):
        """Evaluate AST node, handling literals, string concat, and f-strings.

        This is a custom evaluator that handles more complex expressions than
        ast.literal_eval, including:
        - Literals (strings, numbers, lists, tuples, dicts)
        - String concatenation (ast.BinOp with ast.Add)
        - F-strings (ast.JoinedStr) with variable substitution
        - Variable references (ast.Name) from a known variables dict

        Parameters
        ----------
        node: AST node to evaluate
        variables: Dict of known variable values
            (e.g., {'idx_last_sgl_module': 6})

        Returns
        -------
        Evaluated Python value

        Raises
        ------
        ValueError: If node cannot be safely evaluated
        """
        import ast

        if variables is None:
            variables = {}

        # Handle different node types
        if isinstance(node, ast.Constant):
            return node.value

        elif isinstance(node, ast.List):
            return [self._safe_eval_node(el, variables) for el in node.elts]

        elif isinstance(node, ast.Tuple):
            return tuple(
                self._safe_eval_node(el, variables) for el in node.elts
            )

        elif isinstance(node, ast.Dict):
            keys = [
                self._safe_eval_node(k, variables) if k else None
                for k in node.keys
            ]
            vals = [self._safe_eval_node(v, variables) for v in node.values]
            return dict(zip(keys, vals))

        elif isinstance(node, ast.Set):
            return {self._safe_eval_node(el, variables) for el in node.elts}

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            # String/list concatenation
            left = self._safe_eval_node(node.left, variables)
            right = self._safe_eval_node(node.right, variables)
            return left + right

        elif isinstance(node, ast.JoinedStr):
            # F-string: f"text {var:fmt} more"
            parts = []
            for part in node.values:
                if isinstance(part, ast.Constant):
                    parts.append(str(part.value))
                elif isinstance(part, ast.FormattedValue):
                    val = self._safe_eval_node(part.value, variables)
                    if part.format_spec:
                        # Format spec is also a JoinedStr
                        fmt = self._safe_eval_node(part.format_spec, variables)
                        parts.append(format(val, fmt))
                    else:
                        parts.append(str(val))
            return "".join(parts)

        elif isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            raise ValueError(f"Unknown variable: {node.id}")

        # Python 3.7 compatibility (ast.Str, ast.Num deprecated but may exist)
        elif hasattr(ast, "Str") and isinstance(node, ast.Str):
            return node.s
        elif hasattr(ast, "Num") and isinstance(node, ast.Num):
            return node.n

        raise ValueError(f"Cannot evaluate node: {type(node).__name__}")

    def _load_workflow_definition_alt(self, folder):
        """Load workflow definition from functions (alternative format).

        This handles cases where workflow_modules_sgl and workflow_modules_agg
        are defined inside functions rather than at module level. Uses a custom
        AST evaluator to handle complex expressions like string concatenation,
        f-strings, and variable references.

        Parameters
        ----------
        folder: Path to the folder to search
        """
        import ast

        # print(f"DEBUG: _load_workflow_definition_alt called with folder={folder}")
        workflow_file = os.path.join(folder, "start_workflow.py")

        logger.debug("loading definition (alt)")

        if not os.path.exists(workflow_file):
            logger.debug("No start_workflow.py found in folder")
            print("No start_workflow.py found in folder")
            return

        try:
            # Read and parse the file
            with open(workflow_file, "r") as f:
                source_code = f.read()

            tree = ast.parse(source_code)

            # Find workflow module definitions
            workflow_modules_sgl = None
            workflow_modules_agg = None
            workflow_modules_multi = None

            # Variables dict for resolving variable references in expressions
            variables = {}

            # Helper to safely evaluate AST nodes using the custom evaluator
            def safe_eval_node(node, var_name, variables_dict):
                """Try to evaluate an AST node using custom evaluator.

                Returns None if evaluation fails.
                Note: Do NOT fall back to ast.literal_eval - it's more
                restrictive and cannot handle BinOp nodes (string concat).
                """
                try:
                    return self._safe_eval_node(node, variables_dict)
                except (ValueError, TypeError) as e:
                    logger.debug(f"Could not evaluate {var_name}: {e}")
                    # print(f"DEBUG: Could not evaluate {var_name}: {e}")
                    return None

            def search_assignments(statements, variables_dict):
                """Search statements for workflow variable assignments.

                Returns tuple (sgl, agg, multi) of found values.
                Also updates variables_dict with any idx_last_sgl_module found.
                """
                sgl = None
                agg = None
                multi = None

                for stmt in statements:
                    if isinstance(stmt, ast.Assign):
                        for target in stmt.targets:
                            if isinstance(target, ast.Name):
                                if target.id == "workflow_modules_sgl":
                                    sgl = safe_eval_node(
                                        stmt.value,
                                        "workflow_modules_sgl",
                                        variables_dict,
                                    )
                                    # Update idx_last_sgl_module for later use
                                    if sgl and isinstance(sgl, list):
                                        variables_dict[
                                            "idx_last_sgl_module"
                                        ] = (len(sgl) - 1)
                                        # print(
                                        #     f"DEBUG: Set idx_last_sgl_module="
                                        #     f"{variables_dict['idx_last_sgl_module']}"
                                        # )
                                elif target.id == "workflow_modules_agg":
                                    agg = safe_eval_node(
                                        stmt.value,
                                        "workflow_modules_agg",
                                        variables_dict,
                                    )
                                elif target.id == "workflow_modules_multi":
                                    multi = safe_eval_node(
                                        stmt.value,
                                        "workflow_modules_multi",
                                        variables_dict,
                                    )
                                elif target.id == "idx_last_sgl_module":
                                    # Try to evaluate the variable assignment
                                    try:
                                        val = self._safe_eval_node(
                                            stmt.value, variables_dict
                                        )
                                        variables_dict[
                                            "idx_last_sgl_module"
                                        ] = val
                                        # print(
                                        #     f"DEBUG: Found idx_last_sgl_module "
                                        #     f"assignment: {val}"
                                        # )
                                    except (ValueError, TypeError):
                                        pass
                return sgl, agg, multi

            # First search module-level assignments
            sgl, agg, multi = search_assignments(tree.body, variables)
            if sgl is not None:
                workflow_modules_sgl = sgl
            if agg is not None:
                workflow_modules_agg = agg
            if multi is not None:
                workflow_modules_multi = multi

            # print("DEBUG: After module-level search:")
            # print(f"  workflow_modules_sgl: {workflow_modules_sgl}")
            # print(f"  workflow_modules_agg: {workflow_modules_agg}")
            # print(f"  workflow_modules_multi: {workflow_modules_multi}")
            # print(f"  variables: {variables}")

            # Search inside function definitions if nothing meaningful found
            # Note: search functions if lists are None OR empty
            needs_function_search = (
                (workflow_modules_sgl is None or workflow_modules_sgl == [])
                and (
                    workflow_modules_agg is None or workflow_modules_agg == []
                )
                and (
                    workflow_modules_multi is None
                    or workflow_modules_multi == {}
                )
            )

            if needs_function_search:
                # print("DEBUG: Searching inside function definitions...")
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        # Reset variables for this function scope
                        func_variables = dict(variables)
                        sgl, agg, multi = search_assignments(
                            node.body, func_variables
                        )

                        # Update main variables dict with any found variables
                        variables.update(func_variables)

                        if sgl is not None and workflow_modules_sgl is None:
                            workflow_modules_sgl = sgl
                        if agg is not None and workflow_modules_agg is None:
                            workflow_modules_agg = agg
                        if (
                            multi is not None
                            and workflow_modules_multi is None
                        ):
                            workflow_modules_multi = multi

            # If workflow_modules_sgl was found but workflow_modules_agg was not,
            # try again with the updated variables dict (now has idx_last_sgl_module)
            if (
                workflow_modules_sgl is not None
                and isinstance(workflow_modules_sgl, list)
                and len(workflow_modules_sgl) > 0
                and (
                    workflow_modules_agg is None or workflow_modules_agg == []
                )
            ):
                # print(
                #     "DEBUG: Retrying workflow_modules_agg with updated "
                #     f"variables: {variables}"
                # )

                # Search module level again with updated variables
                for stmt in tree.body:
                    if isinstance(stmt, ast.Assign):
                        for target in stmt.targets:
                            if (
                                isinstance(target, ast.Name)
                                and target.id == "workflow_modules_agg"
                            ):
                                result = safe_eval_node(
                                    stmt.value,
                                    "workflow_modules_agg",
                                    variables,
                                )
                                if result is not None:
                                    workflow_modules_agg = result

                # Search inside functions again with updated variables
                if workflow_modules_agg is None or workflow_modules_agg == []:
                    for node in ast.walk(tree):
                        if isinstance(node, ast.FunctionDef):
                            for stmt in node.body:
                                if isinstance(stmt, ast.Assign):
                                    for target in stmt.targets:
                                        if (
                                            isinstance(target, ast.Name)
                                            and target.id
                                            == "workflow_modules_agg"
                                        ):
                                            result = safe_eval_node(
                                                stmt.value,
                                                "workflow_modules_agg",
                                                variables,
                                            )
                                            if result is not None:
                                                workflow_modules_agg = result

                # if workflow_modules_agg is not None:
                #     print(
                #         f"DEBUG: After retry, found workflow_modules_agg with "
                #         f"{len(workflow_modules_agg)} modules"
                #     )
                # else:
                #     print("DEBUG: After retry, workflow_modules_agg still None")

            # Check for workflow_modules_multi dict format
            if workflow_modules_multi is not None and isinstance(
                workflow_modules_multi, dict
            ):
                logger.debug(
                    "Found workflow_modules_multi dict in function (alt)"
                )
                if workflow_modules_sgl is None:
                    workflow_modules_sgl = workflow_modules_multi.get(
                        "single_dataset_modules"
                    )
                if workflow_modules_agg is None:
                    workflow_modules_agg = workflow_modules_multi.get(
                        "aggregation_modules"
                    )

            # Debug logging
            logger.debug(
                f"Alt loader found: "
                f"workflow_modules_sgl={'list' if isinstance(workflow_modules_sgl, list) else type(workflow_modules_sgl).__name__}, "
                f"workflow_modules_agg={'list' if isinstance(workflow_modules_agg, list) else type(workflow_modules_agg).__name__}, "
                f"workflow_modules_multi={'dict' if isinstance(workflow_modules_multi, dict) else type(workflow_modules_multi).__name__}"
            )
            # print(
            #     f"Alt loader found: "
            #     f"workflow_modules_sgl={'list' if isinstance(workflow_modules_sgl, list) else type(workflow_modules_sgl).__name__}, "
            #     f"workflow_modules_agg={'list' if isinstance(workflow_modules_agg, list) else type(workflow_modules_agg).__name__}, "
            #     f"workflow_modules_multi={'dict' if isinstance(workflow_modules_multi, dict) else type(workflow_modules_multi).__name__}"
            # )

            # Load single dataset workflow if found
            if workflow_modules_sgl is not None and isinstance(
                workflow_modules_sgl, list
            ):
                self._populate_workflow_from_definition(
                    workflow_modules_sgl,
                    self.single_workflow_modules,
                    self.single_workflow_list,
                    "Single Dataset",
                )
                logger.info(
                    f"Loaded {len(workflow_modules_sgl)} modules to "
                    "Single Dataset workflow (alt)"
                )
                # print(
                #     f"Loaded {len(workflow_modules_sgl)} modules to "
                #     "Single Dataset workflow (alt)"
                # )
            else:
                logger.info(
                    "No single dataset modules found in workflow template "
                    "(alt)"
                )
                # print(
                #     "No single dataset modules found in workflow template "
                #     "(alt)"
                # )

            # Load aggregation workflow if found
            if (
                workflow_modules_agg is not None
                and isinstance(workflow_modules_agg, list)
                and len(workflow_modules_agg) > 0
            ):
                self._populate_workflow_from_definition(
                    workflow_modules_agg,
                    self.aggregation_workflow_modules,
                    self.aggregation_workflow_list,
                    "Aggregation",
                )
                logger.info(
                    f"Loaded {len(workflow_modules_agg)} modules to "
                    "Aggregation workflow (alt)"
                )
                # print(
                #     f"Loaded {len(workflow_modules_agg)} modules to "
                #     "Aggregation workflow (alt)"
                # )
                # Set workflow type to "Aggregation Workflow"
                self.workflow_type.setCurrentIndex(1)
            else:
                logger.info(
                    "No aggregation modules found in workflow template (alt)"
                )
                # print(
                #     "No aggregation modules found in workflow template (alt)"
                # )
                # Set workflow type to "Single Workflow"
                self.workflow_type.setCurrentIndex(0)

        except SyntaxError as e:
            logger.error(f"Syntax error in start_workflow.py: {e}")
            print(f"Syntax error in start_workflow.py: {e}")
            QtWidgets.QMessageBox.warning(
                self,
                "Workflow Load Error",
                f"Syntax error in start_workflow.py:\n{str(e)}",
            )
        except Exception as e:
            logger.error(f"Error loading start_workflow.py (alt): {e}")
            print(f"Error loading start_workflow.py (alt): {e}")
            QtWidgets.QMessageBox.warning(
                self,
                "Workflow Load Error",
                f"Failed to load workflow from start_workflow.py:\n{str(e)}",
            )

    def _load_workflow_definition(self, folder):
        """Search for workflow definition file and load workflow modules.

        Parameters
        ----------
        folder: Path to the folder to search
        """
        workflow_file = os.path.join(folder, "start_workflow.py")

        logger.debug("loaing definition")

        if not os.path.exists(workflow_file):
            logger.debug("No start_workflow.py found in folder")
            return

        try:
            # Read raw source to detect run-time options that are not
            # exposed as module-level variables (e.g. find_dnapaint_raw).
            with open(workflow_file, "r") as f:
                source_text = f.read()

            # Dynamically load the Python file
            spec = importlib.util.spec_from_file_location(
                "start_workflow", workflow_file
            )
            if spec is None or spec.loader is None:
                logger.warning("Could not load start_workflow.py")
                return

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Extract workflow definitions
            workflow_modules_sgl = getattr(
                module, "workflow_modules_sgl", None
            )
            workflow_modules_agg = getattr(
                module, "workflow_modules_agg", None
            )

            # Also check for workflow_modules_multi dict format
            # (used by standard_aggregation_workflows.py)
            workflow_modules_multi = getattr(
                module, "workflow_modules_multi", None
            )
            if workflow_modules_multi is not None and isinstance(
                workflow_modules_multi, dict
            ):
                logger.debug(
                    "Found workflow_modules_multi dict at module level"
                )
                if workflow_modules_sgl is None:
                    workflow_modules_sgl = workflow_modules_multi.get(
                        "single_dataset_modules"
                    )
                if workflow_modules_agg is None:
                    workflow_modules_agg = workflow_modules_multi.get(
                        "aggregation_modules"
                    )

            # Debug logging to track what was found
            logger.debug(
                f"Module-level variables found: "
                f"workflow_modules_sgl={'list' if isinstance(workflow_modules_sgl, list) else type(workflow_modules_sgl).__name__}, "
                f"workflow_modules_agg={'list' if isinstance(workflow_modules_agg, list) else type(workflow_modules_agg).__name__}, "
                f"workflow_modules_multi={'dict' if isinstance(workflow_modules_multi, dict) else type(workflow_modules_multi).__name__}"
            )

            # If no modules found at module level, try alternative loader
            if workflow_modules_sgl is None and workflow_modules_agg is None:
                logger.info(
                    "No workflow modules found at module level, trying alternative loader"
                )
                self._load_workflow_definition_alt(folder)
                self._apply_files_mode_from_source(source_text)
                return

            # Load single dataset workflow if present
            if workflow_modules_sgl is not None and isinstance(
                workflow_modules_sgl, list
            ):
                self._populate_workflow_from_definition(
                    workflow_modules_sgl,
                    self.single_workflow_modules,
                    self.single_workflow_list,
                    "Single Dataset",
                )
                logger.info(
                    f"Loaded {len(workflow_modules_sgl)} modules to "
                    "Single Dataset workflow"
                )
            else:
                logger.info(
                    "No single dataset modules found in workflow template"
                )

            # Load aggregation workflow if present
            if (
                workflow_modules_agg is not None
                and isinstance(workflow_modules_agg, list)
                and len(workflow_modules_agg) > 0
            ):
                self._populate_workflow_from_definition(
                    workflow_modules_agg,
                    self.aggregation_workflow_modules,
                    self.aggregation_workflow_list,
                    "Aggregation",
                )
                logger.info(
                    f"Loaded {len(workflow_modules_agg)} modules to "
                    "Aggregation workflow"
                )
                # Set workflow type to "Aggregation Workflow"
                self.workflow_type.setCurrentIndex(1)
            else:
                logger.info(
                    "No aggregation modules found in workflow template"
                )
                # Set workflow type to "Single Dataset Workflow"
                self.workflow_type.setCurrentIndex(0)

            # Restore the input-files mode (explicit / auto-detect / none)
            self._apply_files_mode_from_source(source_text)

            # Restore the GUI dataset table (file layout + per-channel
            # parameters) if the script carries one, so an aggregation /
            # investigation run round-trips exactly.
            gui_table = getattr(module, "_gui_dataset_table", None)
            if isinstance(gui_table, dict):
                self._restore_dataset_table(gui_table)

        except Exception as e:
            logger.error(f"Error loading start_workflow.py: {e}")
            QtWidgets.QMessageBox.warning(
                self,
                "Workflow Load Error",
                f"Failed to load workflow from start_workflow.py:\n{str(e)}",
            )

    def _restore_dataset_table(self, gui_table):
        """Restore the dataset tree and per-channel parameters from a script.

        Counterpart to the ``_gui_dataset_table`` block written at script
        generation. Rebuilds ``self.tree_data`` (datasets, channels, file
        paths, conditions and per-channel tile parameters) and repopulates
        the aggregation/investigation tree, so a saved workflow round-trips
        exactly. Per-channel values are keyed by channel name, so a channel
        renamed later in the GUI still inherits its values (via the rename
        remapping); a channel whose name no longer matches falls back to the
        parameter default.

        Parameters
        ----------
        gui_table : dict
            The restored ``_gui_dataset_table`` mapping, with keys
            ``workflow_type`` and ``tree_data``.
        """
        import copy

        td = gui_table.get("tree_data")
        if not isinstance(td, dict):
            return

        # Switch to the workflow type the table was built for *first*: the
        # type-change handler resets tree_data to defaults, so it must run
        # before we install the restored data.
        workflow_type = gui_table.get("workflow_type")
        if workflow_type in (1, 2):
            self.workflow_type.setCurrentIndex(workflow_type)

        self.tree_data = {
            "datasets": list(td.get("datasets", [])),
            "channels": list(td.get("channels", [])),
            "file_paths": {
                ds: dict(chans)
                for ds, chans in td.get("file_paths", {}).items()
            },
            "conditions": dict(td.get("conditions", {})),
            "tile_params": copy.deepcopy(td.get("tile_params", {})),
        }

        self._sync_tile_params()
        self._populate_tree_from_data()
        self._log_workflow_config_event(
            "tree.restored",
            datasets=len(self.tree_data["datasets"]),
            channels=len(self.tree_data["channels"]),
            tile_params=list(self.tree_data["tile_params"]),
        )

    def _populate_workflow_from_definition(
        self, workflow_def, workflow_list, list_widget, workflow_name
    ):
        """Populate workflow from loaded definition.

        Parameters
        ----------
        workflow_def: List of (module_name, params_dict) tuples
        workflow_list: Target workflow list (single_workflow_modules or aggregation_workflow_modules)
        list_widget: Target QListWidget for display
        workflow_name: Name of the workflow (for logging)
        """
        # Clear existing workflow
        workflow_list.clear()
        list_widget.clear()

        for module_name, params in workflow_def:
            # Store parameters in actionable format (no conversion)
            # Tuples remain tuples, dicts remain dicts, etc.
            workflow_list.append((module_name, params))
        # Render the list (indenting any branch sub-modules).
        self._refresh_workflow_list(list_widget, workflow_list)

        # Per-list audit event. Both _load_workflow_definition and the
        # alt loader funnel through here, so this also covers the early
        # return path where the alt loader is invoked.
        self._log_workflow_config_event(
            "modules.populate_from_definition",
            workflow=workflow_name,
            n_modules=len(workflow_def),
            modules=[
                [name, Window._yaml_safe(params)]
                for name, params in workflow_def
            ],
        )

    def _convert_param_to_gui_format(self, param_value):
        """Convert parameter value from workflow definition to GUI format.

        Parameters
        ----------
        param_value: Parameter value from workflow definition

        Returns
        -------
        tuple: (value_data, command_string)
               value_data can be a string, dict (for nested params), or other type
        """
        # # Handle tuples - check for special commands first
        # if isinstance(param_value, tuple) and len(param_value) >= 2:
        #     first_elem = param_value[0]

        #     # Check for special command markers
        #     if isinstance(first_elem, str):
        #         if first_elem.startswith("$$"):
        #             # Special map command: ("$$map", "key")
        #             command = first_elem[2:]  # Remove $$ prefix
        #             value = str(param_value[1])
        #             return value, command

        #         elif first_elem.startswith("$"):
        #             # Prior result reference: ("$get_previous_module_result", "module, result")
        #             # Convert to GUI format
        #             value = str(param_value[1]) if len(param_value) > 1 else ""
        #             return value, "prior result"

        #     # Not a special command - convert whole tuple to string
        #     return str(param_value), ""

        if isinstance(param_value, tuple):
            if len(param_value) == 1:
                return str(param_value[0]), ""
            elif (len(param_value) == 2) and param_value[1] == "":
                return str(param_value[0]), ""
            else:
                return str(param_value), ""

        # Handle nested dictionaries (for dict parameters)
        if isinstance(param_value, dict):
            # Recursively convert nested parameters
            nested_converted = {}
            for nested_param_name, nested_param_value in param_value.items():
                nested_value, nested_command = (
                    self._convert_param_to_gui_format(nested_param_value)
                )
                nested_converted[nested_param_name] = (
                    nested_value  # (nested_value, nested_command)
                )
            # Return dict as value (not as string)
            return nested_converted, ""

        # Handle lists - convert to string
        if isinstance(param_value, list):
            return str(param_value), ""

        # Default: plain value, no command
        return str(param_value), ""

    def _remap_references_after_change(self, scope, index_map):
        """Keep ``$get_prior_result`` back-references valid after a change.

        Inserting/removing/moving a module renumbers the position-prefixed
        locators (e.g. ``09_find_gold``). This rewrites the affected locators
        across both workflow lists in place and logs each rewrite.

        Parameters
        ----------
        scope : str
            Which workflow changed (``wfref.SINGLE``/``wfref.AGGREGATION``).
        index_map : dict of int to int
            Old-to-new module index mapping for the changed workflow.

        Returns
        -------
        list
            The ``(old_locator, new_locator)`` rewrites that were applied.
        """
        if not index_map:
            return []
        new_single, new_agg, changes = wfref.update_after_index_change(
            self.single_workflow_modules,
            self.aggregation_workflow_modules,
            scope,
            index_map,
        )
        # Slice-assign so list identities held elsewhere stay valid.
        self.single_workflow_modules[:] = new_single
        self.aggregation_workflow_modules[:] = new_agg
        for old_loc, new_loc in changes:
            logger.info(
                f"Workflow edit: updated reference '{old_loc}' -> "
                f"'{new_loc}'."
            )
            self._log_workflow_config_event(
                "modules.reference_remap",
                scope=scope,
                old=old_loc,
                new=new_loc,
            )
        return changes

    def check_workflow_consistency(self):
        """Validate ``$get_prior_result`` back-references and report problems.

        Reports any locator (in either workflow) whose position prefix no
        longer matches the module it names -- e.g. left dangling after a
        module was removed, or hand-edited incorrectly.
        """
        # Flush any pending editor changes so the live model is validated.
        self._update_editing_workflow_item()
        errors = wfref.validate_references(
            self.single_workflow_modules,
            self.aggregation_workflow_modules,
        )
        if not errors:
            QtWidgets.QMessageBox.information(
                self,
                "Workflow consistency",
                "All prior-result references resolve correctly.",
            )
            return
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        box.setWindowTitle("Workflow consistency")
        box.setText(
            f"Found {len(errors)} broken prior-result reference(s). "
            "See details."
        )
        box.setDetailedText("\n\n".join(f"- {e}" for e in errors))
        box.exec()

    def add_module(self):
        """Add the selected module after the currently selected workflow item.

        The module is inserted directly after the row selected in the workflow
        list (so a workflow can be built up in place), or appended to the end
        when nothing is selected. The inserted item becomes the new selection.
        """
        module_name = self.module_combobox.currentText()

        # Capture current parameter values
        param_values = {}
        for param_name, widget_info in self.parameter_widgets.items():
            value = self._get_widget_value(
                widget_info.widget, widget_info.original_type, widget_info
            )
            # Skip None values (from unchecked optional dicts)
            if value is not None:
                param_values[param_name] = value

        # A new branch comes with a summarize_branches join by default: it
        # auto-summarizes the branches' numeric results (no arguments needed).
        # It appears as an indented join row the user can edit or delete.
        if module_name == "branch":
            param_values.setdefault(
                "join_modules", [("summarize_branches", {})]
            )

        # Add to the appropriate workflow list based on selected tab.
        current_tab_index = self.workflow_tabs.currentIndex()
        if current_tab_index == 0:  # Single Dataset Workflow
            list_widget = self.single_workflow_list
            modules = self.single_workflow_modules
            tab = "single"
        elif current_tab_index == 1:  # Aggregation Workflow
            list_widget = self.aggregation_workflow_list
            modules = self.aggregation_workflow_modules
            tab = "aggregation"
        else:  # e.g. Investigation tab -- no module list to add to
            return

        # If a branch sub-row is selected, add the new module into that
        # branch's section (after the selected sub-module) instead of at the
        # top level.
        sel_node = self._selected_node(list_widget)
        if sel_node is not None and sel_node.get("kind") in ("sub", "sub_add"):
            self._add_into_branch(
                list_widget, modules, sel_node, module_name, param_values, tab
            )
            return

        # Insert after the selected top-level module (a selected branch
        # sub-row resolves to its owning branch). Append when nothing selected.
        sel_module = self._selected_module_index(list_widget)
        old_len = len(modules)
        insert_idx = sel_module + 1 if sel_module >= 0 else len(modules)
        modules.insert(insert_idx, (module_name, param_values))

        # Inserting renumbers later modules, so shift any back-references that
        # point at them (in this workflow, and aggregation->single refs).
        scope = wfref.SINGLE if current_tab_index == 0 else wfref.AGGREGATION
        ref_changes = self._remap_references_after_change(
            scope, wfref.insertion_index_map(insert_idx, old_len)
        )
        # If the new module's own references were renumbered, refresh the
        # editor so a later flush cannot write back the stale locators.
        if ref_changes:
            self._populate_stored_parameters(modules[insert_idx][1])

        # Rebuild the list (indented subs) with signals blocked, then point the
        # editing state at the new module and select its row.
        list_widget.blockSignals(True)
        self._refresh_workflow_list(list_widget, modules)
        self.editing_workflow_index = insert_idx
        self.editing_workflow_tab = current_tab_index
        self.editing_workflow_subnode = None
        self._clear_branch_context()
        list_widget.setCurrentRow(
            self._module_item_row(list_widget, insert_idx)
        )
        list_widget.blockSignals(False)

        self._log_workflow_config_event(
            "modules.add",
            tab=tab,
            index=insert_idx,
            module=module_name,
            params=param_values,
        )
        # The insertion point moved; refresh which modules are addable next.
        self._refresh_module_palette()

    # ------------------------------------------------------------------
    # Scope-aware module palette (uses MODULE_REGISTRY)
    # ------------------------------------------------------------------
    def _current_scope(self):
        """Return the :class:`Scope` of the active workflow tab, or None.

        None for tabs without a capability scope (e.g. Investigation), where
        the palette is left unfiltered.
        """
        idx = self.workflow_tabs.currentIndex()
        if idx == 0:
            return Scope.SINGLE
        if idx == 1:
            return Scope.AGGREGATION
        return None

    def _current_workflow_widgets(self):
        """Return ``(list_widget, modules)`` for the active workflow tab."""
        if self.workflow_tabs.currentIndex() == 1:
            return (
                self.aggregation_workflow_list,
                self.aggregation_workflow_modules,
            )
        return self.single_workflow_list, self.single_workflow_modules

    def _available_capabilities(self, modules, upto_idx):
        """Capabilities provided by ``modules[:upto_idx]`` per the registry."""
        available = set()
        for module_name, _ in modules[:upto_idx]:
            spec = MODULE_REGISTRY.get(module_name)
            if spec is not None:
                available |= spec.provides
        return available

    def _refresh_module_palette(self):
        """Rebuild the module dropdown for the current scope and insert point.

        Shows only modules valid in the active workflow's scope, and greys out
        (disables) those whose required inputs are not yet available at the
        point where a new module would be inserted (after the current
        selection). Modules not in the registry are always shown and enabled.
        """
        # The insertion/editing context may have changed; keep the action
        # button's label (Add vs Save) in sync with it.
        self._update_module_button_mode()

        scope = self._current_scope()
        if scope is None:
            return  # leave the palette untouched on scope-less tabs

        list_widget, modules = self._current_workflow_widgets()
        current_row = list_widget.currentRow()
        insert_idx = current_row + 1 if current_row >= 0 else len(modules)
        available = self._available_capabilities(modules, insert_idx)

        previous = self.module_combobox.currentText()
        self.module_combobox.blockSignals(True)
        try:
            self.module_combobox.clear()
            self.module_combobox.addItem("Select module")
            model = self.module_combobox.model()
            show_picasso_set = self.show_picasso_set_checkbox.isChecked()
            for name in self.module_descriptor.get_module_names():
                spec = MODULE_REGISTRY.get(name)
                if spec is not None and scope not in spec.scopes:
                    continue  # hide scope-inappropriate modules
                # hide experimental modules, but keep the current selection
                # visible so an existing row using one stays editable
                if name != previous and self._is_experimental(name):
                    continue
                # keep the current selection visible even when its module
                # set is toggled off (e.g. editing an existing row)
                if name != previous and self._is_hidden_by_module_set(
                    name, show_picasso_set
                ):
                    continue
                self.module_combobox.addItem(name)
                if spec is not None and not spec.requires <= available:
                    item = model.item(self.module_combobox.count() - 1)
                    item.setEnabled(False)
                    item.setToolTip(
                        "Inputs not yet available here: "
                        + ", ".join(sorted(spec.requires - available))
                    )
            # Restore the previous selection if it is still present.
            idx = self.module_combobox.findText(previous)
            self.module_combobox.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            self.module_combobox.blockSignals(False)

    @staticmethod
    def _is_hidden_by_module_set(name, show_picasso_set):
        """True when the set toggle currently hides module ``name``.

        The checkbox toggles the palette between the two module sets:
        unchecked shows the classic picasso-workflow modules, checked shows
        the native-picasso set (``picasso_*``) plus the data loaders and
        savers (``role`` in loader/saver), without which a picasso-set
        workflow could neither start nor persist its results. Both sets can
        still be mixed in one workflow by toggling while building it.

        Parameters
        ----------
        name : str
            A module name from the palette.
        show_picasso_set : bool
            Current state of the picasso-set toggle.
        """
        spec = MODULE_REGISTRY.get(name)
        if show_picasso_set:
            if spec is None:
                return True  # unregistered names belong to the classic set
            return spec.module_set != "picasso" and spec.role not in (
                "loader",
                "saver",
            )
        return spec is not None and spec.module_set == "picasso"

    @staticmethod
    def _is_experimental(name):
        """True when module ``name`` is flagged experimental (palette-hidden).

        Experimental modules are functional and dispatchable from a workflow
        but kept out of the palette until ready for users (see
        :class:`~picasso_workflow.modulespec.ModuleSpec`). An existing
        workflow row that uses one is still inserted on demand by
        :meth:`_module_palette_index`, so it remains editable.

        Parameters
        ----------
        name : str
            A module name from the palette.
        """
        spec = MODULE_REGISTRY.get(name)
        return spec is not None and spec.experimental

    def _module_palette_index(self, module_name):
        """Return the palette index of ``module_name``, inserting if hidden.

        A module may be absent from the palette because the set toggle
        currently hides its module set; insert it so an existing workflow
        row using it can still be displayed and edited. Returns -1 for
        genuinely unknown names.
        """
        index = self.module_combobox.findText(module_name)
        if index < 0 and module_name in MODULE_REGISTRY:
            self.module_combobox.addItem(module_name)
            index = self.module_combobox.count() - 1
        return index

    def _editing_existing_module(self):
        """True when an existing workflow item is selected for editing."""
        return (
            self.editing_workflow_index >= 0 and self.editing_workflow_tab >= 0
        )

    def _update_module_button_mode(self):
        """Label the action button "Save module" while editing, else "Add"."""
        self.add_module_button.setText(
            "Save module" if self._editing_existing_module() else "Add module"
        )

    def _on_module_button(self):
        """Dispatch the action button: save edits, or add a new module.

        When an existing workflow item is selected, clicking the button saves
        the (possibly edited) parameters back to that item instead of adding a
        duplicate. Otherwise it adds the composed module after the selection.
        """
        if self._editing_existing_module():
            self.save_module()
        else:
            self.add_module()

    def save_module(self):
        """Persist edits to the currently selected workflow module in place."""
        # Parameters are captured and written back (only if changed) for the
        # item tracked by editing_workflow_index/_tab.
        self._update_editing_workflow_item()

    # ------------------------------------------------------------------
    # Workflow list rendering with inline branch sub-modules
    # ------------------------------------------------------------------
    # A "branch" module carries nested sub-workflows in its parameters
    # (branch_modules / join_modules). Instead of showing those as raw
    # argument text, the workflow list renders them as indented rows right
    # under the branch. Each QListWidget item carries a node descriptor in
    # its UserRole data so selection / add / remove / reorder resolve to the
    # owning top-level module regardless of the extra indented rows:
    #   {"kind": "module", "top": i, "section": None, "sub": None}
    #   {"kind": "sub",    "top": i, "section": "branch"|"join", "sub": j}

    _WF_NODE_ROLE = Qt.ItemDataRole.UserRole

    def _refresh_workflow_list(self, list_widget, modules):
        """Rebuild ``list_widget`` from ``modules``, indenting branch subs.

        Signals are blocked during the rebuild; callers restore the desired
        selection afterwards.
        """
        role = self._WF_NODE_ROLE
        was_blocked = list_widget.signalsBlocked()
        list_widget.blockSignals(True)
        list_widget.clear()
        for idx, entry in enumerate(modules):
            name = entry[0]
            params = entry[1] if len(entry) > 1 else {}
            item = QtWidgets.QListWidgetItem(f"{idx:02d}: {name}")
            item.setData(
                role,
                {"kind": "module", "top": idx, "section": None, "sub": None},
            )
            list_widget.addItem(item)
            if name == "branch" and isinstance(params, dict):
                for section, key, tag in (
                    ("branch", "branch_modules", ""),
                    ("join", "join_modules", "J"),
                ):
                    submods = params.get(key) or []
                    for j, sub in enumerate(submods):
                        if isinstance(sub, (tuple, list)) and sub:
                            subname = sub[0]
                        else:
                            subname = str(sub)
                        label = f"        {idx:02d}.{tag}{j:02d}  {subname}"
                        sitem = QtWidgets.QListWidgetItem(label)
                        sitem.setData(
                            role,
                            {
                                "kind": "sub",
                                "top": idx,
                                "section": section,
                                "sub": j,
                            },
                        )
                        list_widget.addItem(sitem)
                    if not submods:
                        # Placeholder for an empty section so it can be built
                        # up inline: selecting this row and adding a module
                        # inserts the first sub-module here (sub=-1 -> at 0).
                        label = f"        {idx:02d}.{tag}    + add {section} "
                        label += "module"
                        pitem = QtWidgets.QListWidgetItem(label)
                        pitem.setData(
                            role,
                            {
                                "kind": "sub_add",
                                "top": idx,
                                "section": section,
                                "sub": -1,
                            },
                        )
                        pitem.setForeground(QtGui.QColor("gray"))
                        list_widget.addItem(pitem)
        list_widget.blockSignals(was_blocked)
        # the stepwise target combo mirrors the workflow module lists
        self._refresh_stepwise_targets()

    def _row_node(self, list_widget, row):
        """Return the node descriptor for a list row (or None)."""
        if list_widget is None or row < 0:
            return None
        item = list_widget.item(row)
        if item is None:
            return None
        return item.data(self._WF_NODE_ROLE)

    def _selected_module_index(self, list_widget):
        """Top-level module index of the current selection (-1 if none).

        A selected branch sub-row resolves to its owning branch module.
        """
        row = list_widget.currentRow()
        node = self._row_node(list_widget, row)
        if node is None:
            return row  # legacy 1:1 fallback (no node data)
        return node["top"]

    def _module_item_row(self, list_widget, top_idx):
        """Row of the top-level module item with index ``top_idx`` (-1)."""
        for row in range(list_widget.count()):
            node = self._row_node(list_widget, row)
            if (
                node is not None
                and node.get("kind") == "module"
                and node.get("top") == top_idx
            ):
                return row
        return -1

    def _selected_node(self, list_widget):
        """Full node descriptor for the current selection (or None)."""
        return self._row_node(list_widget, list_widget.currentRow())

    def _locate_row(self, list_widget, selector):
        """Row matching a selector tuple after a rebuild.

        selector is ``("module", top)`` or ``("sub", top, section, sub)``.
        """
        for row in range(list_widget.count()):
            node = self._row_node(list_widget, row)
            if node is None:
                continue
            if selector[0] == "module":
                if node["kind"] == "module" and node["top"] == selector[1]:
                    return row
            elif selector[0] == "sub":
                if (
                    node["kind"] == "sub"
                    and node["top"] == selector[1]
                    and node["section"] == selector[2]
                    and node["sub"] == selector[3]
                ):
                    return row
        return -1

    def _renumber_workflow_items(self, list_widget, modules):
        """Rebuild the workflow list (indented branch subs, correct numbers)."""
        self._refresh_workflow_list(list_widget, modules)

    def _on_workflow_selection_changed(self, current_row):
        """Handle selection change in workflow list - display module in Current Module section."""
        if current_row < 0:
            # Clear editing state when nothing is selected
            self.editing_workflow_index = -1
            self.editing_workflow_tab = -1
            self.editing_workflow_subnode = None
            self._clear_branch_context()
            # Back to "Add" mode and append-at-end availability.
            self._refresh_module_palette()
            self._sync_run_on_channels_control()
            return

        # Save current parameters before loading new selection
        self._update_editing_workflow_item()

        # Get the current tab to determine which workflow list to use
        current_tab_index = self.workflow_tabs.currentIndex()
        list_widget = None
        if current_tab_index == 0:
            list_widget = self.single_workflow_list
        elif current_tab_index == 1:
            list_widget = self.aggregation_workflow_list

        # Resolve the selected row to a top-level module index and, if it is a
        # branch sub-row, to that sub-module within the branch.
        node = self._row_node(list_widget, current_row)

        # A branch "+ add ... module" placeholder is an insertion affordance,
        # not an editable item: put the editor in Add mode (so the action
        # button adds into that branch section) and leave the row selected.
        if node is not None and node.get("kind") == "sub_add":
            self.editing_workflow_index = -1
            self.editing_workflow_tab = -1
            self.editing_workflow_subnode = None
            self._clear_branch_context()
            self._refresh_module_palette()
            self._sync_run_on_channels_control()
            return

        top_index = node["top"] if node is not None else current_row

        modules = None
        if current_tab_index == 0:
            modules = self.single_workflow_modules
        elif current_tab_index == 1:
            modules = self.aggregation_workflow_modules

        # Track which workflow item is being edited
        self.editing_workflow_index = top_index
        self.editing_workflow_tab = current_tab_index
        self.editing_workflow_subnode = None

        if modules is None or not (0 <= top_index < len(modules)):
            self._refresh_module_palette()
            return

        # Load the branch sub-module's own parameters when a sub-row is
        # selected; otherwise the top-level module's parameters.
        to_load = self._branch_submodule_at(modules, node)
        if to_load is not None:
            module_name, param_values, self.editing_workflow_subnode = to_load
        else:
            module_name, param_values = modules[top_index]

        # Show / configure the branch-id selector for a branch sub-module,
        # before the parameters are populated (they resolve per-branch values).
        self._setup_branch_context(modules, node, top_index)

        # Update module combobox to show this module
        index = self._module_palette_index(module_name)
        if index >= 0:
            # Block signals to prevent on_module_changed from firing
            self.module_combobox.blockSignals(True)
            try:
                self.module_combobox.setCurrentIndex(index)
                # Manually trigger widget update since signal is blocked
                self.on_module_changed(module_name)
                # Populate parameters with stored values
                self._populate_stored_parameters(param_values)
                self._validate_parameters()  # Clear red borders
            finally:
                # Always unblock signals, even if exception occurs
                self.module_combobox.blockSignals(False)

        # Reflect what is addable after the newly selected insertion point.
        self._refresh_module_palette()
        # Refresh the per-channel control for the new selection (the
        # _populate_stored_parameters path above also does this, but not when
        # the module is absent from the palette; idempotent if called twice).
        self._sync_run_on_channels_control()

    def _branch_submodule_at(self, modules, node):
        """Return ``(name, params, subnode)`` for a selected branch sub-row.

        ``subnode`` is ``{"section", "sub"}`` for use as
        ``editing_workflow_subnode``. Returns ``None`` when ``node`` is not a
        (valid) branch sub-row, so the caller falls back to the top-level
        module.
        """
        if node is None or node.get("kind") != "sub":
            return None
        top = node["top"]
        if not (0 <= top < len(modules)):
            return None
        branch_params = modules[top][1]
        if not isinstance(branch_params, dict):
            return None
        key = (
            "branch_modules"
            if node.get("section") == "branch"
            else "join_modules"
        )
        submods = branch_params.get(key) or []
        j = node.get("sub")
        if not (isinstance(j, int) and 0 <= j < len(submods)):
            return None
        sub = submods[j]
        if not (isinstance(sub, (tuple, list)) and sub):
            return None
        sub_name = sub[0]
        sub_params = (
            sub[1] if len(sub) > 1 and isinstance(sub[1], dict) else {}
        )
        return sub_name, sub_params, {"section": node["section"], "sub": j}

    @staticmethod
    def _is_branch_override(value):
        """Whether a stored value is a ``("$branch", [v0, v1, ...])`` marker."""
        return (
            isinstance(value, (tuple, list))
            and len(value) >= 2
            and str(value[0]) == "$branch"
            and isinstance(value[1], (list, tuple))
        )

    def _branch_count(self, branch_params):
        """Number of branches declared by a branch module's parameters."""
        n = branch_params.get("n_branches")
        labels = branch_params.get("branch_labels")
        if n is None and labels is not None:
            n = len(labels)
        try:
            return int(n)
        except (TypeError, ValueError):
            return 0

    def _setup_branch_context(self, modules, node, top_index):
        """Configure the branch-id selector and join toggle for the selection.

        The join toggle is shown for any branch sub-module. Per-branch controls
        (branch-id selector + overrides) are shown only for a *branch-section*
        sub-module; join modules run once, so they have no per-branch values.
        """
        self._branch_override_params = {}
        is_sub = node is not None and node.get("kind") == "sub"
        if not (is_sub and 0 <= top_index < len(modules)):
            self._clear_branch_context()
            return
        branch_params = modules[top_index][1]
        if not isinstance(branch_params, dict):
            self._clear_branch_context()
            return

        section = node.get("section")
        # The "join module" toggle is available for any branch sub-module.
        self._set_join_checkbox(checked=(section == "join"), visible=True)

        if section == "join":
            # Join modules are not per branch: no branch-id / overrides.
            self.editing_branch_context = None
            self.branch_id_container.setVisible(False)
            return

        n = self._branch_count(branch_params)
        if n > 0:
            labels = branch_params.get("branch_labels")
            prev = (self.editing_branch_context or {}).get("branch_id", 0)
            branch_id = prev if 0 <= prev < n else 0
            self.editing_branch_context = {
                "n_branches": n,
                "labels": labels,
                "branch_id": branch_id,
            }
            self._populate_branch_id_combobox(n, labels, branch_id)
            self.branch_id_container.setVisible(True)
        else:
            self.editing_branch_context = None
            self.branch_id_container.setVisible(False)

    def _set_join_checkbox(self, checked, visible):
        """Set the 'join module' checkbox state without firing its signal."""
        if not hasattr(self, "join_module_container"):
            return
        self.join_module_checkbox.blockSignals(True)
        self.join_module_checkbox.setChecked(checked)
        self.join_module_checkbox.blockSignals(False)
        self.join_module_container.setVisible(visible)

    def _clear_branch_context(self):
        """Hide the branch-id selector / join toggle and drop the context."""
        self.editing_branch_context = None
        self._branch_override_params = {}
        if hasattr(self, "branch_id_container"):
            self.branch_id_container.setVisible(False)
        if hasattr(self, "join_module_container"):
            self.join_module_container.setVisible(False)

    @staticmethod
    def _strip_branch_overrides(params, branch_id=0):
        """Replace ("$branch", [...]) values with one concrete value.

        Used when a per-branch sub-module becomes a join module: join modules
        run once, so any per-branch override collapses to a single value.
        """

        def walk(value):
            if isinstance(value, dict):
                return {k: walk(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                if (
                    isinstance(value, tuple)
                    and len(value) >= 2
                    and str(value[0]) == "$branch"
                    and isinstance(value[1], (list, tuple))
                ):
                    lst = value[1]
                    if not lst:
                        return None
                    return lst[branch_id] if branch_id < len(lst) else lst[-1]
                seq = [walk(v) for v in value]
                return tuple(seq) if isinstance(value, tuple) else seq
            return value

        return walk(params)

    def _on_join_module_toggled(self, checked):
        """Move the current branch sub-module between branch and join sections."""
        subnode = self.editing_workflow_subnode
        if subnode is None:
            return
        tab = self.editing_workflow_tab
        if tab == 0:
            modules = self.single_workflow_modules
            list_widget = self.single_workflow_list
            tabname = "single"
        elif tab == 1:
            modules = self.aggregation_workflow_modules
            list_widget = self.aggregation_workflow_list
            tabname = "aggregation"
        else:
            return
        top = self.editing_workflow_index
        if not (0 <= top < len(modules)) or modules[top][0] != "branch":
            return
        branch_params = modules[top][1]
        cur_section = subnode["section"]
        target_section = "join" if checked else "branch"
        if cur_section == target_section:
            return

        # Persist pending edits into the current section first.
        self._update_editing_workflow_item()

        src_key = (
            "branch_modules" if cur_section == "branch" else "join_modules"
        )
        dst_key = (
            "join_modules" if target_section == "join" else "branch_modules"
        )
        src = branch_params.setdefault(src_key, [])
        dst = branch_params.setdefault(dst_key, [])
        j = subnode["sub"]
        if not (0 <= j < len(src)):
            return
        name, params = src[j]
        if target_section == "join":
            # collapse any per-branch overrides -- join runs once
            bid = (self.editing_branch_context or {}).get("branch_id", 0)
            params = self._strip_branch_overrides(params, bid)
        del src[j]
        dst.append((name, params))
        new_sub = len(dst) - 1

        # Reselect the moved sub-module in its new section.
        self.editing_workflow_index = -1
        self.editing_workflow_tab = -1
        self.editing_workflow_subnode = None
        self._clear_branch_context()
        self._refresh_workflow_list(list_widget, modules)
        row = self._locate_row(
            list_widget, ("sub", top, target_section, new_sub)
        )
        if row >= 0:
            list_widget.setCurrentRow(row)
        self._refresh_module_palette()
        self._log_workflow_config_event(
            "modules.branch_sub_section_changed",
            tab=tabname,
            index=top,
            to_section=target_section,
            module=name,
        )

    def _populate_branch_id_combobox(self, n, labels, branch_id):
        """Fill the branch-id combobox with ``n`` entries (labelled)."""
        self.branch_id_combobox.blockSignals(True)
        self.branch_id_combobox.clear()
        for k in range(n):
            if labels is not None and k < len(labels):
                self.branch_id_combobox.addItem(f"{k}: {labels[k]}")
            else:
                self.branch_id_combobox.addItem(str(k))
        self.branch_id_combobox.setCurrentIndex(branch_id)
        self.branch_id_combobox.blockSignals(False)

    def _on_branch_id_changed(self, idx):
        """Reload the sub-module's parameters for the newly selected branch."""
        if self.editing_branch_context is None or idx < 0:
            return
        # Flush edits for the previously shown branch id, then switch.
        self._update_editing_workflow_item()
        self.editing_branch_context["branch_id"] = idx

        subnode = self.editing_workflow_subnode
        if subnode is None:
            return
        modules = (
            self.single_workflow_modules
            if self.editing_workflow_tab == 0
            else self.aggregation_workflow_modules
        )
        top = self.editing_workflow_index
        if not (0 <= top < len(modules)):
            return
        branch_params = modules[top][1]
        key = (
            "branch_modules"
            if subnode["section"] == "branch"
            else "join_modules"
        )
        submods = branch_params.get(key) or []
        j = subnode["sub"]
        if 0 <= j < len(submods) and isinstance(submods[j], (tuple, list)):
            sub = submods[j]
            sub_params = (
                sub[1] if len(sub) > 1 and isinstance(sub[1], dict) else {}
            )
            self._populate_stored_parameters(sub_params)
            self._validate_parameters()

    def _highlight_override_row(self, widget_info, on):
        """Highlight (or clear) a parameter row shown as branch-specific."""
        row = getattr(widget_info, "row_widget", None)
        if row is None:
            return
        row.setStyleSheet("background-color: #fff3cd;" if on else "")

    def _apply_param_default_state(
        self, widget_info, use_default, persist=True
    ):
        """Switch a parameter between "use default" and "override".

        In the default state the input widget (and its cmd / per-branch
        controls) is disabled and greyed and shows the spec default, and the
        parameter is omitted from the generated workflow (``_get_widget_value``
        returns ``None``), so the code default applies. In the override state
        the widget is editable and the value is written. Clicking the label
        toggles the two. No-op for parameters without a spec default.
        """
        if not getattr(widget_info, "has_default", False):
            return
        widget_info.use_default = bool(use_default)
        w = widget_info.widget
        lbl = getattr(widget_info, "label", None)
        name = (
            getattr(widget_info, "display_name", None)
            or getattr(widget_info, "param_name", "")
            or ""
        )
        dv = widget_info.default_value
        cmd = getattr(widget_info, "cmd_button", None)
        pbc = getattr(widget_info, "per_branch_checkbox", None)
        if use_default:
            # show the default value, then grey + disable (block signals so
            # setting the value does not trigger a premature auto-save while
            # the form is still being built)
            w.blockSignals(True)
            self._set_widget_value(
                w, dv, widget_info.original_type, widget_info
            )
            w.blockSignals(False)
            w.setEnabled(False)
            if cmd is not None:
                cmd.setEnabled(False)
            if pbc is not None:
                pbc.setEnabled(False)
            if lbl is not None:
                # the greyed value widget already shows the default, so keep
                # the label to just the name and put the hint in the tooltip
                lbl.setText(name)
                lbl.setStyleSheet("color: gray; font-style: italic;")
                if dv is None:
                    lbl.setToolTip(
                        "Unset - the module's own fallback applies. "
                        "Click to set a value."
                    )
                else:
                    lbl.setToolTip(
                        f"Using the code default ({dv}). Click to override."
                    )
        else:
            w.setEnabled(True)
            if cmd is not None:
                cmd.setEnabled(True)
            if pbc is not None:
                pbc.setEnabled(True)
            if lbl is not None:
                lbl.setText(name)
                lbl.setStyleSheet("")
                desc = widget_info.metadata.get("description", "")
                lbl.setToolTip(
                    (desc + "\n" if desc else "")
                    + f"Default: {dv}. Click to use it."
                )
        if persist:
            self._on_parameter_changed()

    def _sync_per_branch_controls(self):
        """Show/populate the per-branch checkboxes for the current form.

        Checkboxes are visible only while editing a branch sub-module, and
        checked for parameters currently carrying a ``("$branch", [...])``
        override.
        """
        active = self.editing_branch_context is not None
        for pname, wi in self.parameter_widgets.items():
            checkbox = getattr(wi, "per_branch_checkbox", None)
            if checkbox is None:
                continue
            checkbox.setVisible(active and wi.original_type != "dict")
            checkbox.blockSignals(True)
            checkbox.setChecked(
                active and pname in self._branch_override_params
            )
            checkbox.blockSignals(False)

    # -- per-channel "run only on channels" control --------------------
    def _editing_single_module_params(self):
        """Params dict of the top-level single-dataset module being edited.

        Returns ``None`` unless a top-level (non branch-sub) module is
        selected in the Single Dataset Workflow tab.
        """
        if self.editing_workflow_tab != 0 or self.editing_workflow_subnode:
            return None
        idx = self.editing_workflow_index
        modules = self.single_workflow_modules
        if not (0 <= idx < len(modules)):
            return None
        params = modules[idx][1]
        return params if isinstance(params, dict) else None

    def _channel_scope_columns(self):
        """Names of channel-scope tile-parameter columns (sorted)."""
        return sorted(
            name
            for name, entry in self._tile_params().items()
            if entry.get("scope") == "channel"
        )

    def _unique_tile_param_name(self, base):
        """A tile-param column name based on ``base`` not already taken."""
        existing = self._tile_params()
        if base not in existing:
            return base
        i = 2
        while f"{base}_{i}" in existing:
            i += 1
        return f"{base}_{i}"

    def _sync_run_on_channels_control(self):
        """Show/populate the per-channel "run only on channels" control.

        Visible only for a selected top-level single-dataset module in an
        aggregation/investigation workflow (where channels exist); reflects the
        module's stored ``#run_on_channels`` column.
        """
        container = getattr(self, "run_on_channels_container", None)
        if container is None:
            return
        params = self._editing_single_module_params()
        is_agg = self.workflow_type.currentIndex() in (1, 2)
        if params is None or not is_agg:
            container.setVisible(False)
            return

        column = params.get(util.RUN_ON_CHANNELS_KEY)
        name_contains = params.get(util.RUN_ON_CHANNELS_NAME_KEY)
        columns = self._channel_scope_columns()
        # Keep an orphaned reference (its column was later removed) visible.
        if column and column not in columns:
            columns = columns + [column]

        widgets = (
            self.run_on_channels_checkbox,
            self.run_on_channels_mode,
            self.run_on_channels_name,
            self.run_on_channels_combo,
        )
        for w in widgets:
            w.blockSignals(True)
        self.run_on_channels_combo.clear()
        self.run_on_channels_combo.addItems(columns)
        if column:
            self.run_on_channels_mode.setCurrentIndex(1)
            self.run_on_channels_stack.setCurrentIndex(1)
            self.run_on_channels_combo.setCurrentText(column)
        else:
            # Default to (and reflect) the name-contains mode.
            self.run_on_channels_mode.setCurrentIndex(0)
            self.run_on_channels_stack.setCurrentIndex(0)
            self.run_on_channels_name.setText(name_contains or "")
        active = bool(column or name_contains)
        self.run_on_channels_checkbox.setChecked(active)
        for w in widgets:
            w.blockSignals(False)
        self.run_on_channels_mode.setEnabled(active)
        self.run_on_channels_stack.setEnabled(active)
        container.setVisible(True)

    def _store_run_on_channels_directive(self, params):
        """Write the active restriction (name substring or column) onto params.

        Clears both directive keys first, then sets the one for the current
        mode. Name mode stores the channel-tag substring; column mode stores a
        per-channel boolean column (auto-creating one if none is chosen).
        """
        params.pop(util.RUN_ON_CHANNELS_KEY, None)
        params.pop(util.RUN_ON_CHANNELS_NAME_KEY, None)
        if self.run_on_channels_mode.currentIndex() == 0:  # name contains
            text = self.run_on_channels_name.text().strip()
            if text:
                params[util.RUN_ON_CHANNELS_NAME_KEY] = text
                self._log_workflow_config_event(
                    "modules.run_on_channels_set",
                    index=self.editing_workflow_index,
                    name_contains=text,
                )
        else:  # column is set
            col = self.run_on_channels_combo.currentText().strip()
            if not col:
                # Auto-create a per-channel boolean column named after the
                # module (ticked per channel in 'Per-Channel Params…').
                module_name = self.single_workflow_modules[
                    self.editing_workflow_index
                ][0]
                col = self._unique_tile_param_name(f"run_{module_name}")
                self.register_tile_param(col, scope="channel", default=False)
            params[util.RUN_ON_CHANNELS_KEY] = col
            self._log_workflow_config_event(
                "modules.run_on_channels_set",
                index=self.editing_workflow_index,
                column=col,
            )

    def _on_run_on_channels_toggled(self, checked):
        """Enable/disable the per-channel restriction for the edited module."""
        params = self._editing_single_module_params()
        if params is None:
            return
        if checked:
            self._store_run_on_channels_directive(params)
        else:
            params.pop(util.RUN_ON_CHANNELS_KEY, None)
            params.pop(util.RUN_ON_CHANNELS_NAME_KEY, None)
            self._log_workflow_config_event(
                "modules.run_on_channels_cleared",
                index=self.editing_workflow_index,
            )
        self._sync_run_on_channels_control()

    def _on_run_on_channels_mode_changed(self, idx):
        """Switch between the name-contains and column restriction modes."""
        self.run_on_channels_stack.setCurrentIndex(idx)
        if self.run_on_channels_checkbox.isChecked():
            params = self._editing_single_module_params()
            if params is not None:
                self._store_run_on_channels_directive(params)

    def _on_run_on_channels_name_changed(self, _text):
        """Store the channel-name substring for the edited module."""
        if not self.run_on_channels_checkbox.isChecked():
            return
        params = self._editing_single_module_params()
        if params is None:
            return
        text = self.run_on_channels_name.text().strip()
        params.pop(util.RUN_ON_CHANNELS_KEY, None)
        if text:
            params[util.RUN_ON_CHANNELS_NAME_KEY] = text
        else:
            params.pop(util.RUN_ON_CHANNELS_NAME_KEY, None)

    def _on_run_on_channels_column_changed(self, _idx):
        """Point the edited module's restriction at the chosen column."""
        if not self.run_on_channels_checkbox.isChecked():
            return
        if self.run_on_channels_mode.currentIndex() != 1:
            return
        params = self._editing_single_module_params()
        if params is None:
            return
        col = self.run_on_channels_combo.currentText().strip()
        if col:
            params.pop(util.RUN_ON_CHANNELS_NAME_KEY, None)
            params[util.RUN_ON_CHANNELS_KEY] = col

    def _on_per_branch_toggled(self, param_name, checked):
        """Convert a parameter to/from a per-branch ("$branch", [...]) value."""
        if self.editing_branch_context is None:
            return
        widget_info = self.parameter_widgets.get(param_name)
        if widget_info is None:
            return
        n = self.editing_branch_context["n_branches"]
        if checked:
            # Seed every branch with the current scalar value.
            value = self._get_widget_value(
                widget_info.widget, widget_info.original_type, widget_info
            )
            self._branch_override_params[param_name] = [value] * max(n, 1)
            self._highlight_override_row(widget_info, True)
        else:
            self._branch_override_params.pop(param_name, None)
            self._highlight_override_row(widget_info, False)
        # Persist the shared<->branch-specific change to the sub-module.
        self._update_editing_workflow_item()

    def _populate_stored_parameters(self, param_values):
        """Populate parameter widgets with stored values from a workflow module.

        Parameters
        ----------
        param_values: Dict of {param_name: value}
        """
        for param_name, widget_info in self.parameter_widgets.items():
            if param_name in param_values:
                value_data = param_values[param_name]

                # Per-branch override ("$branch", [...]) shown in a normal
                # widget for the selected branch id, highlighted. Only when a
                # branch sub-module is being edited (branch context active).
                if self.editing_branch_context is not None and (
                    self._is_branch_override(value_data)
                ):
                    per_branch = list(value_data[1])
                    self._branch_override_params[param_name] = per_branch
                    bid = self.editing_branch_context["branch_id"]
                    if bid < len(per_branch):
                        per_value = per_branch[bid]
                    else:
                        per_value = per_branch[-1] if per_branch else None
                    # a branch-specific value is an override, never a default
                    self._apply_param_default_state(
                        widget_info, False, persist=False
                    )
                    self._set_widget_value(
                        widget_info.widget,
                        per_value,
                        widget_info.original_type,
                        widget_info,
                    )
                    self._highlight_override_row(widget_info, True)
                    continue

                # Check if value is a command tuple (starts with $ or $$)
                if self._is_command_value(value_data):
                    # a command is an override; un-grey before converting
                    self._apply_param_default_state(
                        widget_info, False, persist=False
                    )
                    self._convert_widget_to_textbox(
                        param_name, str(tuple(value_data))
                    )
                    continue

                # A stored value equal to the spec default is treated as
                # "use default" (greyed, omitted on re-save); a different
                # value is an explicit override.
                if getattr(widget_info, "has_default", False) and (
                    value_data == widget_info.default_value
                ):
                    self._apply_param_default_state(
                        widget_info, True, persist=False
                    )
                    self._highlight_override_row(widget_info, False)
                    continue

                self._apply_param_default_state(
                    widget_info, False, persist=False
                )
                # Set value in widget
                self._set_widget_value(
                    widget_info.widget,
                    value_data,
                    widget_info.original_type,
                    widget_info,
                )
                self._highlight_override_row(widget_info, False)
            elif getattr(widget_info, "has_default", False):
                # not in the workflow -> use the code default (greyed)
                self._apply_param_default_state(
                    widget_info, True, persist=False
                )

        # Show/refresh the per-branch checkboxes for the current context.
        self._sync_per_branch_controls()
        # Show/refresh the per-channel "run only on channels" control.
        self._sync_run_on_channels_control()

    def _on_workflow_tab_changed(self, tab_index):
        """Handle workflow tab change - display selected module if any."""
        # Save current parameters before switching tabs
        self._update_editing_workflow_item()

        # Re-scope the palette to the new tab before the lookups below, so the
        # selected module is found among the now scope-appropriate items.
        self._refresh_module_palette()

        if tab_index == 0:  # Single Dataset Workflow
            current_row = self._selected_module_index(
                self.single_workflow_list
            )
            if current_row >= 0 and current_row < len(
                self.single_workflow_modules
            ):
                # Update editing state to new tab/row
                self.editing_workflow_tab = tab_index
                self.editing_workflow_index = current_row
                self.editing_workflow_subnode = None

                module_name, param_values = self.single_workflow_modules[
                    current_row
                ]
                index = self._module_palette_index(module_name)
                if index >= 0:
                    # Block signals to prevent on_module_changed from firing
                    self.module_combobox.blockSignals(True)
                    try:
                        self.module_combobox.setCurrentIndex(index)
                        # Manually trigger widget update since signal is blocked
                        self.on_module_changed(module_name)
                        # Populate parameters with stored values
                        self._populate_stored_parameters(param_values)
                        self._validate_parameters()  # Clear red borders from filled fields
                    finally:
                        # Always unblock signals, even if exception occurs
                        self.module_combobox.blockSignals(False)
        elif tab_index == 1:  # Aggregation Workflow
            current_row = self._selected_module_index(
                self.aggregation_workflow_list
            )
            if current_row >= 0 and current_row < len(
                self.aggregation_workflow_modules
            ):
                # Update editing state to new tab/row
                self.editing_workflow_tab = tab_index
                self.editing_workflow_index = current_row
                self.editing_workflow_subnode = None

                module_name, param_values = self.aggregation_workflow_modules[
                    current_row
                ]
                index = self._module_palette_index(module_name)
                if index >= 0:
                    # Block signals to prevent on_module_changed from firing
                    self.module_combobox.blockSignals(True)
                    try:
                        self.module_combobox.setCurrentIndex(index)
                        # Manually trigger widget update since signal is blocked
                        self.on_module_changed(module_name)
                        # Populate parameters with stored values
                        self._populate_stored_parameters(param_values)
                        self._validate_parameters()  # Clear red borders from filled fields
                    finally:
                        # Always unblock signals, even if exception occurs
                        self.module_combobox.blockSignals(False)

        # The active tab / selected module changed; refresh extra controls.
        self._sync_run_on_channels_control()

    def _on_workflow_type_changed(self, type_index):
        """Handle workflow type change - enable/disable workflow tabs accordingly.

        Parameters
        ----------
        type_index: Index of selected workflow type
                   0 = Single Workflow
                   1 = Aggregation Workflow
                   2 = Investigation Workflow
        """
        # Convert data format if needed
        if type_index == 0:  # Switching TO Single
            if self.tree_data["datasets"]:
                self._tree_to_simple()
        else:  # Switching TO Aggregation/Investigation
            if self.files_table.rowCount() > 0:
                self._simple_to_tree()

        # Switch visible widget
        self.files_stack.setCurrentIndex(type_index)

        # The input-files mode selector is only meaningful for Single
        # Workflow
        self.files_mode_label.setVisible(type_index == 0)
        self.files_mode_combo.setVisible(type_index == 0)

        # Update buttons
        self._update_file_buttons(type_index)

        # Re-apply the files-mode state for the (now current) workflow type
        self._apply_files_mode_state()

        # Tab indices:
        # 0 = Single Dataset Workflow
        # 1 = Aggregation Workflow
        # 2 = Investigation

        if type_index == 0:  # Single Workflow
            # Enable only Single Dataset Workflow tab
            self.workflow_tabs.setTabEnabled(
                0, True
            )  # Single Dataset: enabled
            self.workflow_tabs.setTabEnabled(1, False)  # Aggregation: disabled
            self.workflow_tabs.setTabEnabled(
                2, False
            )  # Investigation: disabled
            # Switch to Single Dataset tab if currently on a disabled tab
            if self.workflow_tabs.currentIndex() != 0:
                self.workflow_tabs.setCurrentIndex(0)

        elif type_index == 1:  # Aggregation Workflow
            # Enable Single Dataset and Aggregation, disable Investigation
            self.workflow_tabs.setTabEnabled(
                0, True
            )  # Single Dataset: enabled
            self.workflow_tabs.setTabEnabled(1, True)  # Aggregation: enabled
            self.workflow_tabs.setTabEnabled(
                2, False
            )  # Investigation: disabled
            # Switch to Aggregation tab if currently on Investigation
            if self.workflow_tabs.currentIndex() == 2:
                self.workflow_tabs.setCurrentIndex(1)

        elif type_index == 2:  # Investigation Workflow
            # Enable all tabs
            self.workflow_tabs.setTabEnabled(
                0, True
            )  # Single Dataset: enabled
            self.workflow_tabs.setTabEnabled(1, True)  # Aggregation: enabled
            self.workflow_tabs.setTabEnabled(2, True)  # Investigation: enabled

        self._refresh_stepwise_targets()
        # The channel-restriction control is only meaningful for
        # aggregation/investigation workflows; refresh its visibility.
        self._sync_run_on_channels_control()

    def _on_stepwise_toggled(self, checked):
        """Enable/disable stepwise mode.

        Stepping is a sequence of resumed runs, so "Continue previous run"
        is forced on (and locked) while stepwise mode is active; its
        previous state is restored when stepping is switched off.
        """
        self.stepwise_target.setEnabled(checked)
        if checked:
            self._continue_previous_before_stepwise = (
                self.continue_previous.isChecked()
            )
            self.continue_previous.setChecked(True)
            self.continue_previous.setEnabled(False)
        else:
            self.continue_previous.setEnabled(True)
            self.continue_previous.setChecked(
                getattr(self, "_continue_previous_before_stepwise", False)
            )

    def _refresh_stepwise_targets(self):
        """Rebuild the stepwise target combo from the current workflows.

        Entries carry ``(phase, index)`` as item data -- phase ``"single"``
        or ``"aggregation"``, matching the runners' ``stop_after``
        convention. For Investigation workflows (stepwise not supported)
        the controls are disabled.
        """
        combo = getattr(self, "stepwise_target", None)
        if combo is None:
            return  # widgets not built yet (early _on_workflow_type_changed)
        # Identify the previous target by its label (phase + index + module
        # name), not just (phase, index): inserting/removing/reordering
        # modules keeps the index but changes which module it names, and we
        # must not silently re-aim the boundary at a different module.
        previous = combo.currentData()
        previous_label = combo.currentText()
        was_enabled = self.stepwise_enable.isChecked()
        combo.blockSignals(True)
        combo.clear()
        type_index = self.workflow_type.currentIndex()
        if type_index == 0:
            for i, (name, _) in enumerate(self.single_workflow_modules):
                combo.addItem(f"{i:02d}: {name}", ("single", i))
        elif type_index == 1:
            for i, (name, _) in enumerate(self.single_workflow_modules):
                combo.addItem(f"single {i:02d}: {name}", ("single", i))
            for i, (name, _) in enumerate(self.aggregation_workflow_modules):
                combo.addItem(
                    f"aggregation {i:02d}: {name}", ("aggregation", i)
                )
        # restore the previous target only if the same module is still at the
        # same (phase, index) -- matched on both the data and the label
        restored = False
        if previous is not None:
            for row in range(combo.count()):
                if (
                    combo.itemData(row) == previous
                    and combo.itemText(row) == previous_label
                ):
                    combo.setCurrentIndex(row)
                    restored = True
                    break
        combo.blockSignals(False)
        supported = type_index in (0, 1) and combo.count() > 0
        self.stepwise_enable.setEnabled(supported)
        if type_index == 2:
            self.stepwise_enable.setToolTip(
                "Stepwise runs are not supported for Investigation workflows."
            )
        # Drop the stepwise selection rather than stop after the wrong module:
        # the previously chosen boundary no longer maps to the same module
        # (edited/removed/reordered), or the workflow type no longer supports
        # stepping.
        if self.stepwise_enable.isChecked() and (
            not supported
            or (was_enabled and previous is not None and not restored)
        ):
            self.stepwise_enable.setChecked(False)
            if supported:
                logger.info(
                    "Stepwise target module no longer exists after the "
                    "workflow edit; cleared the stepwise boundary -- re-select "
                    "a module to run up to."
                )

    def _stepwise_stop_after(self):
        """The configured stepwise boundary, or None when not stepping.

        Returns
        -------
        tuple or None
            ``(phase, index)`` with phase ``"single"`` or ``"aggregation"``.
        """
        if not getattr(self, "stepwise_enable", None):
            return None
        if not self.stepwise_enable.isChecked():
            return None
        return self.stepwise_target.currentData()

    def _set_stepwise_target(self, phase, index):
        """Point the stepwise controls at ``(phase, index)`` and enable them."""
        self.stepwise_enable.setChecked(True)
        combo = self.stepwise_target
        for row in range(combo.count()):
            if combo.itemData(row) == (phase, index):
                combo.setCurrentIndex(row)
                return

    def _show_workflow_context_menu(self, list_widget, phase, pos):
        """Context menu on a workflow module: duplicate it, or run stepwise."""
        item = list_widget.itemAt(pos)
        if item is None:
            return
        node = item.data(self._WF_NODE_ROLE)
        if not node or node.get("kind") != "module":
            return  # branch sub-modules are not duplicable / stepwise targets
        menu = QtWidgets.QMenu(list_widget)
        # Duplicate is always available for a top-level module, so a workflow
        # can hold the same module twice in a row without having to add it
        # elsewhere and move it.
        act_duplicate = menu.addAction("Duplicate module")
        act_local = act_cluster = None
        if self.stepwise_enable.isEnabled():
            menu.addSeparator()
            act_local = menu.addAction("Run up to this module locally")
            act_cluster = menu.addAction("Run up to this module on cluster")
            menu.addSeparator()
            menu.addAction("Set as stepwise run target")
        action = menu.exec(list_widget.mapToGlobal(pos))
        if action is None:
            return
        if action == act_duplicate:
            self._duplicate_module(list_widget, phase, node["top"])
            return
        # every remaining action points the stepwise controls at this module;
        # the run actions additionally launch ("set as target" only sets it)
        self._set_stepwise_target(phase, node["top"])
        if action == act_local:
            self.start_locally()
        elif action == act_cluster:
            self.start_slurm()

    def _duplicate_module(self, list_widget, phase, top):
        """Insert a copy of the top-level module at ``top`` right after it.

        The copy carries the same parameters (deep-copied so the two entries
        are independent) and becomes the new selection, loaded into the editor
        in "Save module" mode. Mirrors :meth:`add_module`'s insert/renumber
        bookkeeping.
        """
        import copy

        if phase == "single":
            modules = self.single_workflow_modules
            scope = wfref.SINGLE
        elif phase == "aggregation":
            modules = self.aggregation_workflow_modules
            scope = wfref.AGGREGATION
        else:
            return
        if not (0 <= top < len(modules)):
            return

        # Flush any unsaved editor edits first so the copy is faithful.
        self._update_editing_workflow_item()

        module_name, param_values = modules[top]
        insert_idx = top + 1
        old_len = len(modules)
        modules.insert(insert_idx, (module_name, copy.deepcopy(param_values)))

        # Inserting renumbers later modules, so shift any back-references that
        # point at them (as add_module does).
        ref_changes = self._remap_references_after_change(
            scope, wfref.insertion_index_map(insert_idx, old_len)
        )
        if ref_changes:
            self._populate_stored_parameters(modules[insert_idx][1])

        # Clear the editing pointer before rebuilding: the insert shifted later
        # indices, so a stale pointer would make the selection handler's
        # pre-load flush write the editor back to the wrong module. With it
        # cleared the flush is a no-op and the handler re-derives the state.
        self.editing_workflow_index = -1
        self.editing_workflow_tab = -1
        self.editing_workflow_subnode = None

        # Rebuild the list and select the copy; letting the selection signal
        # fire loads it into the Current Module editor (in "Save module" mode).
        self._refresh_workflow_list(list_widget, modules)
        list_widget.setCurrentRow(
            self._module_item_row(list_widget, insert_idx)
        )

        self._log_workflow_config_event(
            "modules.duplicate",
            tab=phase,
            index=insert_idx,
            module=module_name,
        )
        self._refresh_module_palette()

    # def on_cluster_use_module_state_change(self, state):
    #     if not self.cluster_use_module.isChecked():
    #         QtWidgets.QMessageBox.warning(
    #             self, "Warning",
    #             "Are you very sure?")

    def remove_selected(self):
        """Remove the selected module (or branch sub-module) from the workflow."""
        current_tab_index = self.workflow_tabs.currentIndex()
        if current_tab_index == 0:
            list_widget = self.single_workflow_list
            modules = self.single_workflow_modules
            tabname = "single"
        elif current_tab_index == 1:
            list_widget = self.aggregation_workflow_list
            modules = self.aggregation_workflow_modules
            tabname = "aggregation"
        else:
            return

        node = self._selected_node(list_widget)
        # A branch "+ add ..." placeholder is not a real module.
        if node is not None and node.get("kind") == "sub_add":
            return
        # Remove a branch sub-module from its section.
        if node is not None and node.get("kind") == "sub":
            self._remove_from_branch(list_widget, modules, node, tabname)
            return

        top = self._selected_module_index(list_widget)
        if 0 <= top < len(modules):
            removed = modules[top][0]
            self._remove_module(list_widget, modules, top)
            self._log_workflow_config_event(
                "modules.remove", tab=tabname, index=top, module=removed
            )

    def _add_into_branch(
        self, list_widget, modules, node, module_name, param_values, tabname
    ):
        """Insert a new module into a branch's section after the selected sub.

        ``node`` may be a ``"sub_add"`` placeholder (``sub == -1``), in which
        case the module becomes the section's first sub-module.
        """
        top = node["top"]
        section = node["section"]
        key = "branch_modules" if section == "branch" else "join_modules"
        branch_params = modules[top][1]
        if not isinstance(branch_params, dict):
            return
        submods = branch_params.setdefault(key, [])
        at = node["sub"] + 1
        submods.insert(at, (module_name, param_values))
        # No top-level index change -> no reference remap (branch-local
        # references are not auto-remapped).
        self.editing_workflow_index = -1
        self.editing_workflow_tab = -1
        self.editing_workflow_subnode = None
        self._clear_branch_context()
        self._refresh_workflow_list(list_widget, modules)
        row = self._locate_row(list_widget, ("sub", top, section, at))
        if row >= 0:
            list_widget.setCurrentRow(row)
        self._refresh_module_palette()
        self._log_workflow_config_event(
            "modules.branch_sub_add",
            tab=tabname,
            index=top,
            section=section,
            sub=at,
            module=module_name,
            params=param_values,
        )

    def _remove_from_branch(self, list_widget, modules, node, tabname):
        """Remove a branch sub-module from its section."""
        top = node["top"]
        section = node["section"]
        j = node["sub"]
        key = "branch_modules" if section == "branch" else "join_modules"
        branch_params = modules[top][1]
        submods = branch_params.get(key)
        if not (isinstance(submods, list) and 0 <= j < len(submods)):
            return
        entry = submods[j]
        removed = (
            entry[0]
            if isinstance(entry, (tuple, list)) and entry
            else str(entry)
        )
        del submods[j]
        self.editing_workflow_index = -1
        self.editing_workflow_tab = -1
        self.editing_workflow_subnode = None
        self._clear_branch_context()
        self._refresh_workflow_list(list_widget, modules)
        # Reselect the branch header so the editor lands somewhere sensible.
        row = self._module_item_row(list_widget, top)
        if row >= 0:
            list_widget.setCurrentRow(row)
        self._refresh_module_palette()
        self._log_workflow_config_event(
            "modules.branch_sub_remove",
            tab=tabname,
            index=top,
            section=section,
            sub=j,
            module=removed,
        )

    def _reorder_module(
        self, list_widget, modules, tab_index, from_row, to_row
    ):
        """Move a module from from_row to to_row, keeping its parameters intact.

        Reordering must not corrupt the parameters of the modules involved.
        Before swapping, any pending widget edits are flushed to the module
        currently being edited (at its pre-swap index). After swapping, the
        editing index is repointed to the moved module's new row and the
        selection is updated with the list-widget signal blocked, so the
        selection-changed handler does not re-save the editor widgets onto a
        now-stale index.
        """
        # Persist any pending edits to the currently edited item *before*
        # the swap, while indices still match the editor widgets.
        self._update_editing_workflow_item()

        # Swap the module tuples (name, params) in the data model.
        modules[from_row], modules[to_row] = (
            modules[to_row],
            modules[from_row],
        )

        # The two rows swapped positions; remap references accordingly.
        scope = wfref.SINGLE if tab_index == 0 else wfref.AGGREGATION
        ref_changes = self._remap_references_after_change(
            scope, {from_row: to_row, to_row: from_row}
        )

        # Refresh the displayed numbering/labels (indenting branch subs).
        self._renumber_workflow_items(list_widget, modules)

        # The editor widgets still show the moved module; point the editing
        # state at its new index and move the selection to its row without
        # triggering a stale save/reload through currentRowChanged.
        self.editing_workflow_index = to_row
        self.editing_workflow_tab = tab_index
        self.editing_workflow_subnode = None
        self._clear_branch_context()
        list_widget.blockSignals(True)
        list_widget.setCurrentRow(self._module_item_row(list_widget, to_row))
        list_widget.blockSignals(False)
        # If the moved module's own references were renumbered, refresh the
        # editor so a later flush cannot write back the stale locators.
        if ref_changes:
            self._populate_stored_parameters(modules[to_row][1])
        # Selection was moved with signals blocked; refresh palette explicitly.
        self._refresh_module_palette()

    def _remove_module(self, list_widget, modules, index):
        """Remove the top-level module at ``index``, keeping others intact.

        ``index`` is a module index (not a display row). Clearing the editing
        state before the rebuild prevents the selection-changed handler from
        flushing the editor widgets onto a now-stale index. The list is rebuilt
        (indenting branch subs), then a clean selection is restored so the
        editor reloads the correct module.
        """
        # We are deleting the item that may currently be in the editor; drop
        # the editing state so no stale save happens during the mutation.
        self.editing_workflow_index = -1
        self.editing_workflow_tab = -1
        self.editing_workflow_subnode = None

        old_len = len(modules)
        del modules[index]
        self._refresh_workflow_list(list_widget, modules)

        # Removing renumbers the following modules; shift references to them.
        # References to the removed module itself are left dangling on purpose
        # and surface in the consistency check.
        scope = (
            wfref.SINGLE
            if modules is self.single_workflow_modules
            else wfref.AGGREGATION
        )
        self._remap_references_after_change(
            scope, wfref.deletion_index_map(index, old_len)
        )

        # Restore a valid selection (and reload the editor) if any modules
        # remain, clamping to the last module when the tail was removed.
        if modules:
            new_index = min(index, len(modules) - 1)
            list_widget.setCurrentRow(
                self._module_item_row(list_widget, new_index)
            )
        # Cover the now-empty case (no selection event fires to refresh).
        self._refresh_module_palette()

    def move_up(self):
        """Move the selected module (or branch sub-module) up."""
        self._move_selected(-1)

    def move_down(self):
        """Move the selected module (or branch sub-module) down."""
        self._move_selected(1)

    def _move_selected(self, direction):
        """Move the current selection up (-1) or down (+1).

        Branch-aware: a top-level module swaps with its neighbour, or moves
        *into* an adjacent branch as a sub-module. A branch sub-module reorders
        within its section, or (at the section edge) moves *out* to a top-level
        module next to the branch. Top-level index changes remap
        ``$get_prior_result`` back-references; branch-local references are not
        remapped (the workflow consistency check flags any that break).
        """
        tab = self.workflow_tabs.currentIndex()
        if tab == 0:
            list_widget = self.single_workflow_list
            modules = self.single_workflow_modules
            tabname = "single"
        elif tab == 1:
            list_widget = self.aggregation_workflow_list
            modules = self.aggregation_workflow_modules
            tabname = "aggregation"
        else:
            return

        node = self._selected_node(list_widget)
        if node is None:
            return
        # A branch "+ add ..." placeholder is not a real module.
        if node.get("kind") == "sub_add":
            return

        # Flush pending edits before restructuring the data model.
        self._update_editing_workflow_item()
        old_len = len(modules)
        if node["kind"] == "module":
            result = self._move_top_module(
                modules, node["top"], direction, old_len
            )
        else:
            result = self._move_branch_sub(modules, node, direction, old_len)
        if result is None:
            return
        selector, index_map = result

        if index_map:
            scope = wfref.SINGLE if tab == 0 else wfref.AGGREGATION
            self._remap_references_after_change(scope, index_map)

        # Clear editing state so the reselect reloads the editor cleanly.
        self.editing_workflow_index = -1
        self.editing_workflow_tab = -1
        self.editing_workflow_subnode = None
        self._clear_branch_context()

        self._refresh_workflow_list(list_widget, modules)
        row = self._locate_row(list_widget, selector)
        if row >= 0:
            list_widget.setCurrentRow(row)  # fires handler -> reload editor
        self._refresh_module_palette()
        self._log_workflow_config_event(
            "modules.move",
            tab=tabname,
            direction=direction,
            selector=list(selector),
        )

    def _move_top_module(self, modules, top, direction, old_len):
        """Move a top-level module; may absorb it into an adjacent branch.

        Returns ``(selector, index_map)`` or None if the move is impossible.
        """
        target = top + direction
        if not (0 <= target < len(modules)):
            return None
        neighbour = modules[target]
        if neighbour[0] == "branch" and isinstance(neighbour[1], dict):
            # Move this module INTO the adjacent branch.
            bmods = neighbour[1].setdefault("branch_modules", [])
            jmods = neighbour[1].setdefault("join_modules", [])
            entry = modules[top]
            del modules[top]
            index_map = wfref.deletion_index_map(top, old_len)
            if direction > 0:
                # Was above the branch; becomes its first sub-module. After
                # deleting `top`, the branch now sits at index `top`.
                bmods.insert(0, entry)
                return ("sub", top, "branch", 0), index_map
            # Was below the branch (target = top - 1); enters at the branch's
            # last position -- the last join module, or the last branch module
            # if there is no join section.
            if jmods:
                jmods.append(entry)
                return ("sub", target, "join", len(jmods) - 1), index_map
            bmods.append(entry)
            return ("sub", target, "branch", len(bmods) - 1), index_map
        # Plain neighbour: swap.
        modules[top], modules[target] = modules[target], modules[top]
        return ("module", target), {top: target, target: top}

    def _move_branch_sub(self, modules, node, direction, old_len):
        """Move a branch sub-module.

        The branch's rows form a continuous sequence -- ``branch_modules``
        then ``join_modules`` -- bordered by the top-level modules before and
        after the branch. Moving crosses those boundaries: a sub-module can
        reorder within its section, cross between the branch and join sections,
        or move out to a top-level module next to the branch.

        Returns ``(selector, index_map)`` or None.
        """
        top = node["top"]
        section = node["section"]
        j = node["sub"]
        branch_params = modules[top][1]
        bmods = branch_params.setdefault("branch_modules", [])
        jmods = branch_params.setdefault("join_modules", [])
        submods = bmods if section == "branch" else jmods
        if not (0 <= j < len(submods)):
            return None

        # Reorder within the same section.
        new_j = j + direction
        if 0 <= new_j < len(submods):
            submods[j], submods[new_j] = submods[new_j], submods[j]
            return ("sub", top, section, new_j), None

        entry = submods[j]
        if section == "branch":
            if direction < 0:
                # First branch sub, up -> top-level before the branch.
                del submods[j]
                modules.insert(top, entry)
                return ("module", top), wfref.insertion_index_map(top, old_len)
            # Last branch sub, down.
            del submods[j]
            if jmods:
                # Cross into the join section as its first module.
                jmods.insert(0, entry)
                return ("sub", top, "join", 0), None
            # No join section -> top-level after the branch.
            modules.insert(top + 1, entry)
            return (
                ("module", top + 1),
                wfref.insertion_index_map(top + 1, old_len),
            )
        # Join section.
        if direction < 0:
            # First join sub, up -> into the branch section as its last module.
            del submods[j]
            bmods.append(entry)
            return ("sub", top, "branch", len(bmods) - 1), None
        # Last join sub, down -> top-level after the branch.
        del submods[j]
        modules.insert(top + 1, entry)
        return (
            ("module", top + 1),
            wfref.insertion_index_map(top + 1, old_len),
        )

    def create_python_script(
        self, host_cluster, login_node, filename="start_workflow.py"
    ):
        """Generate a Python workflow script from current GUI settings.

        Parameters
        ----------
        filename: Name of the output script file
        """
        from datetime import datetime

        # Get workflow type
        workflow_type_index = self.workflow_type.currentIndex()
        workflow_type_names = [
            "Single Workflow",
            "Aggregation Workflow",
            "Investigation Workflow",
        ]
        workflow_type_name = (
            workflow_type_names[workflow_type_index]
            if workflow_type_index < len(workflow_type_names)
            else "Unknown"
        )

        # Investigation workflows cannot currently be generated from the GUI:
        # the emitted driver is out of sync with InvestigationWorkflowCoordinator
        # (constructor signature and run entry points differ), so a generated
        # script would fail at import/run. Refuse here with a clear message
        # rather than writing a broken script.
        if workflow_type_index == 2:
            QtWidgets.QMessageBox.warning(
                self,
                "Investigation workflow not supported",
                "Generating a runnable script for Investigation workflows "
                "from the GUI is not currently supported: the generator is "
                "out of sync with InvestigationWorkflowCoordinator's API.\n\n"
                "Use a Single or Aggregation workflow, or drive "
                "InvestigationWorkflowCoordinator from a hand-written script.",
            )
            return None

        # Single Workflow input-files mode (combo index): 0 = explicit
        # file list, 1 = auto-detect raw files in the results folder at
        # run time, 2 = no input files (run the workflow exactly once).
        # The mode is only meaningful for Single Workflow.
        files_mode = (
            self.files_mode_combo.currentIndex()
            if workflow_type_index == 0
            else 0
        )
        use_autodetect = files_mode == 1
        no_input_files = files_mode == 2

        # Validate tree data for Aggregation/Investigation workflows
        if workflow_type_index > 0:  # Tree-based workflows
            errors = self._validate_tree_data()
            if errors:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Validation Errors",
                    "Cannot generate script:\n\n" + "\n".join(errors[:10]),
                )
                return None

        # Build datasets dict based on workflow type
        datasets = {}

        if workflow_type_index == 0 and (use_autodetect or no_input_files):
            # Auto-detect: datasets are discovered at run time by
            # find_dnapaint_raw. No input files: the workflow runs once
            # with no datasets. Either way, no dict is baked in.
            pass

        elif workflow_type_index == 0:  # Single Workflow
            # Use simple table format
            for row in range(self.files_table.rowCount()):
                name_item = self.files_table.item(row, 0)
                path_item = self.files_table.item(row, 1)
                if name_item and path_item:
                    name = name_item.text()
                    path = path_item.text()
                    if (path[0] == "'" and path[-1] == "'") or (
                        path[0] == '"' and path[-1] == '"'
                    ):
                        path = path[1:-1]
                    path = self.pathparser.convert_path(path, host_cluster)

                    # Create lists for values
                    if name not in datasets:
                        datasets[name] = []
                    datasets[name].append(path)

        elif workflow_type_index == 1:  # Aggregation Workflow
            datasets = self._flatten_tree_to_datasets(
                host_cluster, with_conditions=False
            )

        else:  # Investigation Workflow
            datasets = self._flatten_tree_to_datasets(
                host_cluster, with_conditions=True
            )

        # Helper function to format parameter values
        def format_value(value):
            """Format a parameter value for Python code."""
            if isinstance(value, str):
                # # Check if it's a command reference
                # if value.startswith(("before@", "start@", "sum(", "max(", "min(")):
                #     # Command references are stored as strings but should be tuples in code
                #     # Parse the format: "timing@index: module.result" or "cmd(timing@...)"
                #     if "(" in value:
                #         # Extract command and reference
                #         cmd = value.split("(")[0]
                #         ref = value[len(cmd)+1:-1]  # Remove cmd( and )
                #         return f'("{cmd}", "{ref}")'
                #     else:
                #         # Direct reference like "before@0: module.result"
                #         return f'("$get_previous_module_result", "{value}")'

                # Check if it looks like a path
                if (
                    "/" in value
                    or "\\" in value
                    or value.endswith(
                        (".yaml", ".hdf5", ".h5", ".tif", ".png", ".jpg")
                    )
                ):
                    # Convert path from local to host machine style
                    converted_path = self.pathparser.convert_path(
                        value, host_cluster
                    )
                    # Use os.path.join for path-like strings
                    parts = converted_path.replace("\\", "/").split("/")
                    if len(parts) > 1:
                        if parts[0] == "":
                            parts[0] = "/"
                        return f"os.path.join({', '.join(repr(p) for p in parts)})"

                return repr(value)
            elif isinstance(value, dict):
                # Format nested dicts recursively
                items = [
                    f"{repr(k)}: {format_value(v)}" for k, v in value.items()
                ]
                return "{" + ", ".join(items) + "}"
            elif isinstance(value, (list, tuple)):
                items = [format_value(v) for v in value]
                bracket = "[" if isinstance(value, list) else "("
                close = "]" if isinstance(value, list) else ")"
                return bracket + ", ".join(items) + close
            elif value is None:
                return "None"
            elif isinstance(value, bool):
                return "True" if value else "False"
            else:
                return str(value)

        # Format workflow modules
        def format_modules(modules):
            """Format list of (module_name, params) tuples as Python code."""
            if not modules:
                return "[]"

            lines = ["["]
            for module_name, params in modules:
                lines.append("    (")
                lines.append(f'        "{module_name}",')
                lines.append("        {")

                for param_name, param_value in params.items():
                    formatted_value = format_value(param_value)
                    lines.append(
                        f'            "{param_name}": {formatted_value},'
                    )

                lines.append("        },")
                lines.append("    ),")
            lines.append("]")
            return "\n".join(lines)

        # Generate script content
        script_lines = [
            "#!/usr/bin/env python",
            '"""',
            f"Script Name: {filename}",
            "Generated by: picasso-workflow GUI",
            f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Workflow type: {workflow_type_name}",
            '"""',
            "import os",
        ]
        if not use_autodetect and not no_input_files:
            # io.save_info writes src_loc.yaml from the explicit datasets
            # dict. In auto-detect mode find_dnapaint_raw handles that
            # itself; in no-input-files mode there is no src_loc.yaml.
            script_lines.append("from picasso import io")

        # Add appropriate import based on workflow type
        if workflow_type_index == 0:  # Single Workflow
            if use_autodetect:
                script_lines.append(
                    "from picasso_workflow.metaworkflow import "
                    "find_dnapaint_raw, SingleWorkflowCoordinator"
                )
            else:
                script_lines.append(
                    "from picasso_workflow.metaworkflow import SingleWorkflowCoordinator"
                )
        elif workflow_type_index == 1:  # Aggregation Workflow
            script_lines.append(
                "from picasso_workflow.metaworkflow import AggregationWorkflowCoordinator"
            )
        elif workflow_type_index == 2:  # Investigation Workflow
            script_lines.append(
                "from picasso_workflow.metaworkflow import InvestigationWorkflowCoordinator"
            )

        cf_url = self.confluence_url_edit.text()
        if cf_url == "":
            cf_url = "os.getenv('CONFLUENCE_URL')"
        else:
            cf_url = f'"{cf_url}"'
        cf_username = self.confluence_username_edit.text()
        if cf_username == "":
            cf_username = "os.getenv('CONFLUENCE_USERNAME')"
        else:
            cf_username = f'"{cf_username}"'
        cf_space = self.confluence_space_edit.text()
        if cf_space == "":
            cf_space = "os.getenv('CONFLUENCE_SPACE')"
        else:
            cf_space = f'"{cf_space}"'
        # The token is a secret: never bake it into the generated script,
        # always read it from the environment at run time.
        cf_token = "os.getenv('CONFLUENCE_TOKEN')"
        cf_ppage = self.confluence_parent_page_edit.text()
        if cf_ppage == "":
            cf_ppage = "os.getenv('CONFLUENCE_BASE_PAGE')"
        else:
            cf_ppage = f'"{cf_ppage}"'

        script_lines.extend(
            [
                "",
                "",
                "# Confluence configuration (set via environment variables)",
                f"confluence_url = {cf_url}",
                f"confluence_token = {cf_token}",
                f"confluence_space = {cf_space}",
                f"confluence_username = {cf_username}",
                f"base_page = {cf_ppage}",
            ]
        )

        if not use_autodetect and not no_input_files:
            # Explicit dataset configuration. In auto-detect mode the
            # datasets dict is built at run time by find_dnapaint_raw; in
            # no-input-files mode there is no datasets dict at all.
            script_lines.extend(
                [
                    "",
                    "",
                    "# Dataset configuration",
                    "datasets = {",
                ]
            )
            # Add datasets
            for key, values in datasets.items():
                if isinstance(values, list) and len(values) == 1:
                    formatted = format_value(values[0])
                    script_lines.append(f"    {repr(key)}: {formatted},")
                else:
                    script_lines.append(f"    {repr(key)}: [")
                    for value in values:
                        formatted = format_value(value)
                        script_lines.append(f"        {formatted},")
                    script_lines.append("    ],")
            script_lines.append("}")

            # Persist the GUI dataset table (file layout, conditions, and
            # per-channel parameter columns/values) so an aggregation /
            # investigation workflow round-trips exactly when reloaded into
            # the GUI. Runtime uses the `datasets` dict above; this block is
            # read only by the GUI on load.
            if workflow_type_index in (1, 2):
                import pprint

                gui_table = {
                    "workflow_type": workflow_type_index,
                    "tree_data": self.tree_data,
                }
                script_lines.extend(
                    [
                        "",
                        "# GUI dataset table - restored on reload into the "
                        "picasso-workflow GUI.",
                        "_gui_dataset_table = "
                        + pprint.pformat(
                            gui_table, width=79, sort_dicts=False
                        ),
                    ]
                )

        script_lines.extend(
            [
                "",
                "",
                "# Single dataset workflow modules",
            ]
        )
        script_lines.append(
            "workflow_modules_sgl = "
            + format_modules(self.single_workflow_modules)
        )

        script_lines.extend(
            [
                "",
                "",
                "# Aggregation workflow modules",
            ]
        )
        script_lines.append(
            "workflow_modules_agg = "
            + format_modules(self.aggregation_workflow_modules)
        )

        main_lines = [
            "",
            "",
            'if __name__ == "__main__":',
            "    # Get working directory",
            "    # working_folder = os.path.dirname(os.path.abspath(__file__))",
            "    working_folder = os.environ.get('PWD', os.getcwd())",
        ]
        if use_autodetect:
            main_lines.extend(
                [
                    "    # parse the working folder for DNA-PAINT raw"
                    " datasets to analyse",
                    "    datasets, src_loc_file = "
                    "find_dnapaint_raw(working_folder)",
                ]
            )
        elif not no_input_files:
            main_lines.extend(
                [
                    "    src_loc_file = os.path.join(working_folder, 'src_loc.yaml')",
                    "    io.save_info(src_loc_file, [datasets])",
                ]
            )
        if not no_input_files:
            main_lines.extend(
                [
                    "",
                    "    print('datasets', datasets)",
                    "    print('src_loc', src_loc_file)",
                ]
            )
        main_lines.extend(
            [
                "    analysis_name = os.path.split(working_folder)[-1]",
                "",
            ]
        )
        script_lines.extend(main_lines)

        # Add coordinator creation based on workflow type
        always_save = self.always_save.isChecked()
        continue_previous = self.continue_previous.isChecked()
        document_confluence = self.document_confluence_checkbox.isChecked()
        document_html = self.document_html_checkbox.isChecked()
        # stepwise development boundary; stepping is a sequence of resumed
        # runs, so it implies continue_previous (the UI enforces this too)
        stop_after = self._stepwise_stop_after()
        if stop_after is not None:
            continue_previous = True
        if workflow_type_index == 0:  # Single Workflow
            # script_lines.extend([
            #     "    # Create single workflow runner",
            #     "    runner = WorkflowRunner(",
            #     "        working_folder=working_folder,",
            #     "        analysis_name=analysis_name,",
            #     "        confluence_url=confluence_url,",
            #     "        confluence_space=confluence_space,",
            #     "        confluence_token=confluence_token,",
            #     "        confluence_username=confluence_username,",
            #     "        base_page=base_page,",
            #     "    )",
            #     "",
            #     "    # Run workflow",
            #     "    runner.run_workflow(workflow_modules_sgl)",
            # ])
            if no_input_files:
                # run the workflow exactly once with no dataset; the
                # marker comment lets the GUI restore the mode on load.
                src_loc_arg_line = f"        None,  {self._NOFILES_MARKER}"
            else:
                src_loc_arg_line = "        src_loc_file,"
            script_lines.extend(
                [
                    "    # Create single workflow coordinator",
                    "    coordinator = SingleWorkflowCoordinator(",
                    src_loc_arg_line,
                    "        analysis_name, working_folder,",
                    "        confluence_url, confluence_space, confluence_token,",
                    "        confluence_username=confluence_username,",
                    "        base_page=base_page,",
                    f"        dest_machine='{login_node}',",
                    f"        always_save={always_save},",
                    f"        document_confluence={document_confluence},",
                    f"        document_html={document_html},",
                    "    )",
                    "",
                    "    # Run workflow",
                    "    coordinator.run_analysis(",
                    "        workflow_modules_sgl,",
                    f"        continue_previous_runners={continue_previous},",
                ]
            )
            if stop_after is not None:
                script_lines.append(
                    f"        stop_after={stop_after[1]},"
                    "  # stepwise run boundary"
                )
            script_lines.append("    )")
        elif workflow_type_index == 1:  # Aggregation Workflow
            script_lines.extend(
                [
                    "    # Create aggregation workflow coordinator",
                    "    coordinator = AggregationWorkflowCoordinator(",
                    "        src_loc_file, analysis_name, working_folder,",
                    "        confluence_url, confluence_space, confluence_token,",
                    "        confluence_username=confluence_username,",
                    "        base_page=base_page,",
                    f"        dest_machine='{login_node}',",
                    f"        always_save={always_save},",
                    f"        document_confluence={document_confluence},",
                    f"        document_html={document_html},",
                    "    )",
                    "",
                    "    # Run analysis",
                    "    coordinator.run_analysis(",
                    "        workflow_modules_sgl,",
                    "        workflow_modules_agg,",
                    f"        continue_previous_runners={continue_previous},",
                ]
            )
            if stop_after is not None:
                script_lines.append(
                    f"        stop_after=({stop_after[0]!r}, "
                    f"{stop_after[1]}),  # stepwise run boundary"
                )
            script_lines.append("    )")
        elif workflow_type_index == 2:  # Investigation Workflow
            # NOTE: unreachable - create_python_script returns early for
            # Investigation workflows (see the guard above). This emitted
            # driver is stale vs InvestigationWorkflowCoordinator's current
            # constructor/run API and is kept only as a starting point for a
            # future fix; update it (and drop the guard) before relying on it.
            script_lines.extend(
                [
                    "    # Create investigation workflow coordinator",
                    "    coordinator = InvestigationWorkflowCoordinator(",
                    "        src_loc_file, analysis_name, working_folder,",
                    "        confluence_url, confluence_space, confluence_token,",
                    "        base_page=base_page,",
                    "        confluence_username=confluence_username,",
                    f"        dest_machine='{login_node}',",
                    f"        always_save={always_save},",
                    f"        document_confluence={document_confluence},",
                    f"        document_html={document_html},",
                    "    )",
                    "",
                    "    # Run investigation",
                    "    coordinator.run_investigation(workflow_modules_sgl, workflow_modules_agg)",
                ]
            )

        script_lines.append("")  # Final newline

        # Write script to file
        script_content = "\n".join(script_lines)

        # Get output path from results folder
        results_folder = self.results_folder_display.text()
        if results_folder:
            output_path = os.path.join(results_folder, filename)
        else:
            output_path = filename

        # write with UNIX style newlines ('\n') instead of DOS ('\r\n')
        with open(output_path, "w", newline="\n") as f:
            f.write(script_content)

        # Make script executable on Unix systems
        import stat

        try:
            st = os.stat(output_path)
            os.chmod(
                output_path,
                st.st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH,
            )
        except Exception:
            pass  # Windows doesn't support chmod

        # print(f"Created workflow script: {output_path}")
        return output_path

    def _populate_cluster_partitions(self, host_cluster):
        """Fill the Partition dropdown for the selected cluster.

        Reads the partitions configured for ``host_cluster`` from config
        ``SlurmPartitions``. Preserves the current selection when it is still
        valid for the new cluster, otherwise selects ``SlurmDefault.partition``
        (if offered) or the first listed partition; clears the field when the
        cluster has no configured partitions (so no ``--partition`` is
        emitted).
        """
        options = [
            str(p)
            for p in CONFIG.get("SlurmPartitions", {}).get(
                str(host_cluster), []
            )
        ]
        default = str(CONFIG.get("SlurmDefault", {}).get("partition", ""))
        current = self.cluster_partition_combo.currentText().strip()
        # Muted while we rebuild so the reset does not re-trigger handlers.
        self.cluster_partition_combo.blockSignals(True)
        self.cluster_partition_combo.clear()
        self.cluster_partition_combo.addItems(options)
        if current in options:
            self.cluster_partition_combo.setCurrentText(current)
        elif default in options:
            self.cluster_partition_combo.setCurrentText(default)
        elif options:
            self.cluster_partition_combo.setCurrentText(options[0])
        else:
            self.cluster_partition_combo.setCurrentText("")
        self.cluster_partition_combo.blockSignals(False)

    def _configured_modules(self, host_cluster):
        """Modules configured for ``host_cluster``
        (``ClusterEnvironment.<host>.Modules``), as a list of strings."""
        cluster_env = CONFIG.get("ClusterEnvironment", {}).get(
            str(host_cluster), {}
        )
        return [str(m) for m in (cluster_env or {}).get("Modules", []) or []]

    def _populate_cluster_modules(self, host_cluster):
        """Fill the Modules field for the selected cluster.

        Sets the space-separated `module load` list from config
        (``ClusterEnvironment.<host>.Modules``). Preserves a manual edit: only
        an untouched field (still equal to the previously applied default, or
        empty) follows the new cluster's default.
        """
        new_default = " ".join(self._configured_modules(host_cluster))
        current = self.cluster_modules_edit.text().strip()
        if current == "" or current == self._cluster_modules_default:
            self.cluster_modules_edit.setText(new_default)
        self._cluster_modules_default = new_default

    def _apptainer_config(self, host_cluster):
        """Resolved Apptainer settings for ``host_cluster``.

        Thin wrapper over :func:`slurm_submit.apptainer_config` (shared with the
        admin console); returns ``(image_dir, module, bind_paths)``.
        """
        return apptainer_config(host_cluster)

    def _open_admin_console(self):
        """Open the cluster admin console (Apptainer images, queue, usage).

        A separate top-level window (reused across opens), lazy-importing the
        admin GUI so a PyQt/import problem surfaces a message rather than
        blocking startup.
        """
        try:
            from picasso_workflow.admin.qt import AdminWindow
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            QtWidgets.QMessageBox.critical(
                self,
                "Admin console",
                f"Could not open the admin console: {exc}",
            )
            return
        win = getattr(self, "_admin_window", None)
        # A cached window whose underlying C++ object was deleted (e.g. a future
        # DeleteOnClose) is not None but raises on access -- recreate in that
        # case rather than crashing.
        if win is not None:
            try:
                win.isVisible()
            except RuntimeError:
                win = None
        if win is None:
            win = AdminWindow(self)
            self._admin_window = win
        win.show()
        win.raise_()
        win.activateWindow()

    def _open_manual_to_workflow_wizard(self):
        """Open the wizard that reconstructs a workflow from a manual analysis.

        Scans a manually-performed analysis folder, maps its saved steps back to
        workflow modules, and (on Apply) populates the Files tree and module
        lists here. Opened *non-modally*, and as an independent top-level window
        (``Qt.Window``) rather than a parented child dialog, so it can be stacked
        *behind* the main GUI -- useful for keeping the reconstructed steps
        visible to compare against once they have been applied to the GUI.
        Lazy-imported so a PyQt/import problem surfaces a message rather than
        blocking startup.
        """
        try:
            from picasso_workflow.wizard_manual_to_workflow import (
                ManualToWorkflowWizard,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            QtWidgets.QMessageBox.critical(
                self,
                "Manual → Workflow",
                f"Could not open the wizard: {exc}",
            )
            return
        # Open with NO Qt parent so the wizard is a fully independent top-level
        # window that can be stacked *behind* the main GUI (a parented window
        # gets a transient-parent hint that most window managers force to float
        # above its parent, even with the Qt.Window flag). The main window is
        # passed separately so the wizard can still apply its result back to it.
        # Keep a reference so the non-modal window is not garbage-collected.
        wizard = ManualToWorkflowWizard(parent=None, main_window=self)
        wizard.setModal(False)
        self._manual_wizard = wizard
        wizard.show()
        wizard.raise_()
        wizard.activateWindow()

    def _populate_cluster_images(self, host_cluster):
        """Set the Apptainer image field's default for the selected cluster.

        Local only (no SSH): pre-selects ``picasso-workflow-<version>.sif``
        when a reliable name can be formed, else blank -- but only when the
        field is untouched (empty, or still the last programmatically applied
        value), so a manual pick survives a cluster switch. Use the "List"
        button to fill the dropdown from the shared folder over SSH. The
        field's tooltip shows the configured ``image_dir``.
        """
        image_dir, _module, _binds = self._apptainer_config(host_cluster)
        default = self._image_version_default
        self.cluster_image_combo.setToolTip(
            "Apptainer image to run the workflow inside. Shared folder: "
            f"{image_dir or '(unset: configure ClusterApptainer.image_dir)'}. "
            "Editable; click 'List' to see the .sif files actually present."
        )
        current = self.cluster_image_combo.currentText().strip()
        if current == "" or current == self._cluster_image_default:
            self.cluster_image_combo.setCurrentText(default)
        self._cluster_image_default = default

    def _maybe_autolist_cluster_images(self):
        """Lazily populate the image dropdown the first time it is shown.

        Fires once, when the Run tab's "Run on SLURM Cluster" sub-tab first
        becomes visible, so the user doesn't have to hit "List" to see the
        shared folder's images. The listing is an SSH round-trip, so it is
        deferred to actual use (not startup -- that would connect on every
        launch even for users who never submit to the cluster) and runs
        off-thread via :meth:`_refresh_cluster_images`.

        The one-shot flag is consumed only once a listing actually launches
        (in :meth:`_refresh_cluster_images`), so a view that can't attempt
        yet -- no ``image_dir`` configured, or the connection can't be built
        -- retries on the next view rather than silently giving up for the
        session.
        """
        if self._cluster_images_autolisted:
            return
        # Only when the cluster sub-tab is the one actually on screen.
        if not self.run_tabs.isVisible() or self.run_tabs.currentIndex() != 0:
            return
        self._refresh_cluster_images(auto=True)

    def _refresh_cluster_images(self, auto=False):
        """List the shared folder's .sif images over SSH into the dropdown.

        Runs the (blocking) SSH listing on a background thread so the GUI
        never freezes; the dropdown is filled on the GUI thread when it
        returns (:meth:`_on_cluster_images_listed`).

        Best-effort: on any SSH/listing failure the editable field is left
        as-is (the user can still type a name by hand). ``auto=False`` (the
        explicit "List" button) reports failures/emptiness in a dialog;
        ``auto=True`` (the one-shot lazy populate) stays silent so an
        offline/misconfigured cluster can't nag on first view.
        """
        # Re-entry guard: one listing at a time (the lazy populate and a
        # button click can race).
        if getattr(self, "_cluster_image_thread", None) is not None:
            return
        host_cluster = str(self.cluster_host_combo.currentText())
        image_dir, _module, _binds = self._apptainer_config(host_cluster)
        if not image_dir:
            if not auto:
                QtWidgets.QMessageBox.warning(
                    self,
                    "No image folder configured",
                    "ClusterApptainer.image_dir is not set in config.yaml, "
                    "so there is no shared folder to list. Configure it, or "
                    "type the image filename by hand.",
                )
            return
        try:
            comm = self._ensure_slurm_communicator(host_cluster)
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            if not auto:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Could not list images",
                    f"Connecting to {host_cluster} failed:\n{exc}",
                )
            return
        # List the folder (basenames, one per line) and filter to .sif
        # client-side off-thread. Listing the directory itself -- rather than
        # globbing `*.sif` with stderr suppressed -- means a real failure
        # (missing dir, no read permission) surfaces as a non-zero exit with a
        # message, instead of looking like an empty folder.
        try:
            worker = _ClusterImageListWorker(
                comm, image_dir, host_cluster, auto
            )
            thread = QtCore.QThread(self)
            worker.moveToThread(thread)
            # Keep the worker alive for the thread's lifetime (PyQt may GC it
            # before ``started`` fires otherwise).
            thread._pw_worker = worker
            thread.started.connect(worker.run)
            # Connect the bound method (a QObject slot living in the GUI
            # thread), NOT a lambda: a context-less functor connection would
            # run in the worker thread and mutate widgets off the GUI thread.
            # The worker echoes image_dir/host/auto back through the signal.
            worker.finished.connect(self._on_cluster_images_listed)
            worker.finished.connect(thread.quit)
            worker.finished.connect(worker.deleteLater)
            thread.finished.connect(thread.deleteLater)
            thread.finished.connect(self._forget_cluster_image_thread)
            self._cluster_image_thread = thread
            if auto:
                # Consume the one-shot now that a listing has launched, so a
                # later failure (offline cluster) doesn't re-trigger an SSH
                # connect on every tab view this session.
                self._cluster_images_autolisted = True
            # aboutToQuit->_stop_cluster_image_thread is connected once in
            # __init__.
            thread.start()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug(f"Could not start the image listing: {exc}")

    def _on_cluster_images_listed(
        self, images, error, image_dir, host_cluster, auto
    ):
        """Fill the image dropdown from an off-thread listing (GUI thread).

        ``images`` is ``None`` on failure (``error`` carries the message),
        else the sorted list of ``.sif`` basenames.
        """
        if images is None:
            if not auto:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Could not list images",
                    f"Listing {image_dir} on {host_cluster} failed "
                    f"({error}).",
                )
            return
        if not images:
            if not auto:
                QtWidgets.QMessageBox.information(
                    self,
                    "No images found",
                    f"No .sif files found in {image_dir} on {host_cluster}.",
                )
            return
        current = self.cluster_image_combo.currentText().strip()
        self.cluster_image_combo.blockSignals(True)
        self.cluster_image_combo.clear()
        self.cluster_image_combo.addItems(images)
        # Keep the current pick if still offered, else the version default when
        # present on the mount, else the first listed image.
        if current in images:
            chosen = current
        elif self._image_version_default in images:
            chosen = self._image_version_default
        else:
            chosen = images[0]
        self.cluster_image_combo.setCurrentText(chosen)
        self.cluster_image_combo.blockSignals(False)
        # Record the programmatically applied value so a later cluster switch
        # treats it as a default (re-applying that cluster's version default),
        # not as a hand-typed manual pick.
        self._cluster_image_default = chosen

    def _forget_cluster_image_thread(self):
        self._cluster_image_thread = None

    def _stop_cluster_image_thread(self):
        """Quit/join the image-listing thread on shutdown.

        Destroying a live QThread aborts the process. Clears the reference
        first (closeEvent and aboutToQuit both call this) and tolerates the
        C++ object already being torn down after normal completion.
        """
        thread = getattr(self, "_cluster_image_thread", None)
        self._cluster_image_thread = None
        if thread is None:
            return
        try:
            thread.quit()
            thread.wait()
        except RuntimeError:
            pass

    # ------------------------------------------------------------------ #
    # Live progress monitor
    # ------------------------------------------------------------------ #

    # SLURM states that mean the job has stopped (no point polling further)
    _SLURM_TERMINAL = {
        "COMPLETED",
        "FAILED",
        "TIMEOUT",
        "OUT_OF_MEMORY",
        "CANCELLED",
        "NODE_FAIL",
        "BOOT_FAIL",
        "DEADLINE",
        "PREEMPTED",
    }
    _SLURM_COLORS = {
        "PENDING": "#9e9e9e",
        "RUNNING": "#1976d2",
        "COMPLETING": "#1976d2",
        "COMPLETED": "#2e7d32",
        "FAILED": "#c62828",
        "TIMEOUT": "#c62828",
        "OUT_OF_MEMORY": "#c62828",
        "CANCELLED": "#c62828",
        "NODE_FAIL": "#c62828",
    }

    def _build_progress_monitor(self, parent_layout):
        """Build the live progress widgets and the polling timer.

        The monitor fuses two sources: the SLURM job state (authority on
        whether the job is alive and, on failure, why) and the run's
        ``progress.json`` (authority on which module and how far). Neither
        alone is complete -- a killed job freezes ``progress.json`` mid-module
        while only SLURM knows it died.

        Parameters
        ----------
        parent_layout : QtWidgets.QLayout
            The layout to add the monitor widgets to.
        """
        # monitor state (also used when running locally)
        self._monitor_remote_folder = getattr(
            self, "_monitor_remote_folder", None
        )
        self._monitor_local_folder = getattr(
            self, "_monitor_local_folder", None
        )
        self._monitor_busy = False
        self._local_process = None
        # wall time of this session's local launch; used to scope progress
        # states to the current run (None = no launch this session)
        self._local_run_started_dt = None

        box = QtWidgets.QGroupBox("Live progress")
        box_layout = QtWidgets.QVBoxLayout(box)

        # top row: SLURM state chip + auto-refresh controls
        top_row = QtWidgets.QHBoxLayout()
        self.monitor_state_label = QtWidgets.QLabel("Job state: -")
        self.monitor_state_label.setStyleSheet(
            "padding: 2px 8px; border-radius: 4px; color: white; "
            "background-color: #9e9e9e;"
        )
        # Fixed vertical size: the state chip must not absorb the box's extra
        # height when it is resized - only the module tree should grow.
        self.monitor_state_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        top_row.addWidget(self.monitor_state_label)
        top_row.addStretch(1)

        self.autorefresh_checkbox = QtWidgets.QCheckBox("Auto-refresh (15s)")
        self.autorefresh_checkbox.setChecked(True)
        self.autorefresh_checkbox.stateChanged.connect(
            self._on_autorefresh_toggled
        )
        top_row.addWidget(self.autorefresh_checkbox)

        refresh_now_button = QtWidgets.QPushButton("Refresh now")
        refresh_now_button.clicked.connect(self._refresh_monitor)
        top_row.addWidget(refresh_now_button)
        box_layout.addLayout(top_row)

        # overall progress bar. Fixed vertical size, as the state chip: the
        # bar keeps its natural height when the box is resized.
        self.overall_progress_bar = QtWidgets.QProgressBar()
        self.overall_progress_bar.setRange(0, 100)
        self.overall_progress_bar.setValue(0)
        self.overall_progress_bar.setFormat("Overall: %p%")
        self.overall_progress_bar.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        box_layout.addWidget(self.overall_progress_bar)

        # per-module / per-dataset tree. This is the only element that grows
        # vertically: a minimum height keeps it usable, an Expanding policy plus
        # the layout stretch factor make it - and nothing else - absorb the
        # box's extra height.
        self.module_tree = QtWidgets.QTreeWidget()
        self.module_tree.setHeaderLabels(
            ["#", "Module", "Status", "%", "Elapsed"]
        )
        self.module_tree.setRootIsDecorated(False)
        self.module_tree.setMinimumHeight(180)
        self.module_tree.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        header = self.module_tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        box_layout.addWidget(self.module_tree, 1)

        parent_layout.addWidget(box)

        # polling timer. 15 s because each SSH round-trip (squeue/sacct/cat)
        # can take several seconds; a shorter interval would stack requests.
        self.monitor_timer = QtCore.QTimer(self)
        self.monitor_timer.setInterval(15000)
        self.monitor_timer.timeout.connect(self._refresh_monitor)

    def _on_autorefresh_toggled(self, _state):
        """Start/stop the polling timer when the checkbox is toggled."""
        if self.autorefresh_checkbox.isChecked():
            self._start_monitor()
        else:
            self.monitor_timer.stop()

    def _start_monitor(self):
        """Start polling (immediate refresh, then every 15 s)."""
        if self.autorefresh_checkbox.isChecked():
            self.monitor_timer.start()
        self._refresh_monitor()

    def _stop_monitor(self):
        """Stop the polling timer."""
        self.monitor_timer.stop()

    def _configure_ssh_from_run_tab(self):
        """Open the SSH-setup dialog targeted at the Run-tab's selected node.

        The button's ``clicked`` signal would otherwise pass Qt's ``checked``
        bool straight into ``on_configure_ssh(default_host=...)``, so the dialog
        pre-filled the *first* configured host instead of the selected one.
        """
        host_cluster = str(self.cluster_host_combo.currentText()).strip()
        login_node = (CONFIG.get("SlurmLoginNodes") or {}).get(
            host_cluster, host_cluster
        )
        # Pass the cluster KEY as the label so a successful test saves back to
        # that key (SlurmLoginNodes[host_cluster] = login_node) instead of
        # adding a new host entry keyed by the hostname.
        self.on_configure_ssh(
            default_host=login_node, default_label=host_cluster or None
        )

    def on_configure_ssh(self, default_host=None, default_label=None):
        """Open the SSH-setup dialog; refresh the Run-tab cluster fields.

        On accept, the dialog has persisted the node to the per-user
        ``config.yaml`` and reloaded ``CONFIG``; mirror that into the host
        combo (add/select the saved label) and the username field.
        ``default_host`` pre-fills the dialog's login-node field (e.g. when
        opened from the Doctor tab for a specific cluster). Returns the saved
        cluster label, or ``None`` if the dialog was cancelled / saved nothing.
        """
        default_username = self.cluster_username_edit.text().strip() or None
        dialog = SshSetupDialog(
            self,
            default_username=default_username,
            default_host=default_host,
            default_label=default_label,
        )
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        label = getattr(dialog, "saved_label", None)
        if not label:
            return None
        # Rebuild the host combo from the reloaded CONFIG and select the saved
        # node. The combo is editable, so an addItem is safe even if present.
        existing = {
            self.cluster_host_combo.itemText(i)
            for i in range(self.cluster_host_combo.count())
        }
        for host in CONFIG.get("SlurmLoginNodes", {}):
            if host not in existing:
                self.cluster_host_combo.addItem(host)
                existing.add(host)
        idx = self.cluster_host_combo.findText(label)
        if idx >= 0:
            self.cluster_host_combo.setCurrentIndex(idx)
        else:
            self.cluster_host_combo.setCurrentText(label)
        self.cluster_username_edit.setText(
            getattr(dialog, "saved_username", "")
            or self.cluster_username_edit.text()
        )
        # Drop any cached communicator so the next op uses the new settings.
        self.slurm_communicator = None
        self._slurm_comm_host = None
        return label

    def _ensure_slurm_communicator(self, host_cluster):
        """Return a :class:`SlurmCommunicator` for ``host_cluster``.

        Cached by host, so both job submission and the progress monitor share
        one connection. Building it here (rather than only at submit time)
        lets the monitor attach to a run started in a previous GUI session
        from just the cluster fields. Does not test the connection -- callers
        that need that (submission) call ``test_connection`` themselves.

        Parameters
        ----------
        host_cluster : str
            Cluster key (looked up in ``CONFIG['SlurmLoginNodes']``).

        Returns
        -------
        SlurmCommunicator
        """
        if (
            getattr(self, "slurm_communicator", None) is not None
            and getattr(self, "_slurm_comm_host", None) == host_cluster
        ):
            return self.slurm_communicator
        login_node = CONFIG.get("SlurmLoginNodes", {})[host_cluster]
        if self.cluster_username_edit.text().strip() == "$USER":
            username = getpass.getuser()
        else:
            username = self.cluster_username_edit.text().strip()
        # match the historical discovery: prefer id_rsa, else id_ed25519,
        # falling back to the last candidate path if neither exists.
        ssh_key_path = None
        for sshpath in (
            os.path.join(os.path.expanduser("~"), ".ssh", "id_rsa"),
            os.path.join(os.path.expanduser("~"), ".ssh", "id_ed25519"),
        ):
            ssh_key_path = sshpath
            if os.path.exists(sshpath):
                break
        self.slurm_communicator = SlurmCommunicator(
            login_node, username, port=22, ssh_key_path=ssh_key_path
        )
        self._slurm_comm_host = host_cluster
        return self.slurm_communicator

    def _run_ssh(self, message, fn):
        """Run a blocking SSH/SLURM call off the GUI thread, keeping the app
        responsive with an animated status-bar message.

        A synchronous ``ssh`` round-trip on the GUI thread freezes the window
        (no repaint, no animation) for the seconds it takes to connect. This
        runs ``fn`` in a worker thread and spins a nested event loop until it
        finishes -- so the status bar shows ``message`` with moving dots and the
        window stays responsive -- then returns ``fn()``'s value (re-raising its
        exception). Reentry (e.g. the monitor timer firing mid-call) runs inline
        to avoid stacking event loops / a double busy cursor.
        """
        if getattr(self, "_ssh_busy", False):
            return fn()
        self._ssh_busy = True
        self._begin_ssh_busy(message)
        self._ssh_holder = {}
        self._ssh_loop = QtCore.QEventLoop()
        worker = _SshCallWorker(fn)
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread._pw_worker = worker  # keep alive until the thread ends
        thread.started.connect(worker.run)
        # Bound-method slot on this (GUI-thread) QObject so the cross-thread
        # signal is QUEUED to the GUI thread -- it is processed inside
        # loop.exec() even if the worker finishes first, avoiding a quit-before-
        # exec hang.
        worker.finished.connect(self._on_ssh_call_done)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        try:
            thread.start()
            self._ssh_loop.exec()
        finally:
            self._end_ssh_busy()
            self._ssh_busy = False
        holder = self._ssh_holder
        if "ok" not in holder:
            # The nested loop was quit by something other than the worker
            # (e.g. the app closing mid-call) -- don't crash on a missing
            # payload; surface a clear error instead.
            raise RuntimeError("the SSH call did not complete")
        if not holder["ok"]:
            raise holder["payload"]
        return holder["payload"]

    def _on_ssh_call_done(self, ok, payload):
        self._ssh_holder["ok"] = ok
        self._ssh_holder["payload"] = payload
        self._ssh_loop.quit()

    def _begin_ssh_busy(self, message):
        """Show ``message`` in the status bar with an animated trailing ellipsis
        and a busy cursor (started by :meth:`_run_ssh`)."""
        self._ssh_busy_message = message
        self._ssh_busy_dots = 0
        QtWidgets.QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
        timer = getattr(self, "_ssh_busy_timer", None)
        if timer is None:
            timer = QtCore.QTimer(self)
            timer.timeout.connect(self._tick_ssh_busy)
            self._ssh_busy_timer = timer
        self._tick_ssh_busy()  # paint immediately, don't wait a tick
        timer.start(400)

    def _tick_ssh_busy(self):
        self._ssh_busy_dots = (self._ssh_busy_dots + 1) % 4
        self.statusBar().showMessage(
            self._ssh_busy_message + "." * self._ssh_busy_dots
        )

    def _end_ssh_busy(self):
        timer = getattr(self, "_ssh_busy_timer", None)
        if timer is not None:
            timer.stop()
        self.statusBar().clearMessage()
        QtWidgets.QApplication.restoreOverrideCursor()

    def _login_node_probe(self, comm):
        """Probe the login-node SSH connection; return ``(ok, detail)``.

        ``batch_mode=True`` so a missing / unauthorised key fails fast with a
        real ssh error instead of hanging on an interactive password prompt
        (the GUI has no TTY). ``detail`` is the ssh stderr, surfaced to the
        user so a failure is self-diagnosing (publickey denied vs name
        resolution vs timeout) rather than a bare "could not connect".
        """
        try:
            result = comm.execute_ssh_command(
                'echo "Connection test successful"', batch_mode=True
            )
        except Exception as e:  # pragma: no cover - defensive
            return False, str(e)
        if result.get("success"):
            return True, ""
        return False, (result.get("stderr") or "").strip()

    def _resolve_monitor_target(self):
        """Point the monitor at a run, deriving from the Run-tab fields.

        This makes ``Refresh now`` work on a run started in a previous GUI
        session: fill in the results folder (and, for a cluster run, the job
        ID + cluster host) and refresh. A run launched from this session has
        already set the target explicitly; the fields are used as the source
        of truth here so changing them re-points the monitor.

        - job ID present -> cluster mode: (re)connect and map the results
          folder to its host path.
        - no job ID -> local mode: poll the local results-folder tree.
        """
        results_folder = self.results_folder_display.text().strip()
        for q in ('"', "'"):
            if results_folder[:1] == q and results_folder[-1:] == q:
                results_folder = results_folder[1:-1]
        if not results_folder:
            return
        job_id = self.job_id_input.text().strip()
        proc = self._local_process
        local_alive = proc is not None and proc.poll() is None
        # While a local run this session is still alive, keep monitoring it:
        # a stale cluster Job-ID left in the field must not flip the monitor
        # back to cluster mode and hide the running local run.
        if job_id and not local_alive:
            host_cluster = str(self.cluster_host_combo.currentText())
            if host_cluster and host_cluster in CONFIG.get(
                "SlurmLoginNodes", {}
            ):
                try:
                    self._ensure_slurm_communicator(host_cluster)
                    self._monitor_local_folder = None
                    self._monitor_remote_folder = self.pathparser.convert_path(
                        results_folder, host_cluster
                    )
                except Exception as e:
                    logger.debug(f"monitor: could not connect cluster: {e}")
        elif os.path.isdir(results_folder):
            # no job ID: monitor a local results folder directly. If this is a
            # different folder than the one launched this session (e.g. the
            # user re-pointed the field and hit Refresh now), drop the
            # launch-scoped state so the inspected folder's own runs show --
            # otherwise launch-time scoping filters them all out and the dead
            # previous process paints a false "failed" badge.
            if (
                not local_alive
                and results_folder != self._monitor_local_folder
            ):
                self._local_run_started_dt = None
                self._local_process = None
            self._monitor_local_folder = results_folder

    def _refresh_monitor(self):
        """Poll SLURM + every stage's progress.json and update the display.

        Runs synchronously (like the existing job-status buttons); a busy
        guard prevents overlapping polls when an SSH round-trip is slow.
        Collects *all* stages (aggregation top-level + each single dataset +
        the aggregation stage), not just the newest, so the whole run is
        shown rather than one arbitrary stage.
        """
        if self._monitor_busy:
            return
        self._monitor_busy = True
        try:
            # derive what to poll from the Run-tab fields, so a run started
            # in a previous session can be attached to by 'Refresh now'.
            self._resolve_monitor_target()
            slurm = None
            states = []
            job_id = self.job_id_input.text().strip()
            if self._monitor_local_folder:
                states = pwprogress.read_all_progress(
                    self._monitor_local_folder
                )
                # the folder accumulates progress files across runs; scope
                # to the run launched this session (stale states from an
                # earlier run otherwise show as e.g. "running" forever)
                states = self._scope_states_to_local_launch(states)
            else:
                comm = getattr(self, "slurm_communicator", None)
                if job_id and comm is not None:
                    try:
                        slurm = comm.get_job_status(int(job_id))
                    except Exception as e:
                        logger.debug(f"monitor: job status failed: {e}")
                    try:
                        states = comm.fetch_all_progress(
                            self._monitor_remote_folder
                        )
                    except Exception as e:
                        logger.debug(f"monitor: fetch_progress failed: {e}")
            # The results folder accumulates one subfolder per run, so a poll
            # returns every past run's progress too. Scope to the current job
            # so a still-PENDING resubmission shows nothing rather than the
            # previous run's (completed) progress. Cluster runs only: local
            # states carry no job id (a stale id left in the field would
            # filter them all away); they are scoped by launch time above.
            if not self._monitor_local_folder:
                states = self._scope_states_to_current_run(states, job_id)
            self._update_monitor_display(slurm, states)
            self._maybe_stop_monitor(slurm, states)
        except Exception as e:
            logger.warning(f"monitor refresh error: {e}")
        finally:
            self._monitor_busy = False

    def _scope_states_to_current_run(self, states, job_id):
        """Keep only the current run's progress states.

        The results folder accumulates one timestamped subfolder per run (each
        with its own progress.json files), so polling the tree returns every
        past run too. Each state records the ``job_id`` of the submission that
        wrote it (see ``progress.ProgressManager``), so keep only the stages
        stamped with the current one -- while a resubmission is still PENDING
        this yields nothing rather than a previous run's progress. A continued
        run re-adopts an earlier ``report_name`` whose ``_<id>`` token was
        dropped, so the recorded ``job_id`` (not the name) is what identifies
        it. For progress files written before that field existed, fall back to
        matching the job-id token in the ``report_name``. With no job id (local
        monitoring) the states are returned unchanged.

        Parameters
        ----------
        states : list of dict
            The progress states read from the run tree.
        job_id : str
            The current SLURM job id, or empty.

        Returns
        -------
        list of dict
            The states belonging to the current run.
        """
        if not states or not job_id:
            return states
        job_id = str(job_id)
        # match the job id as a whole ``_<id>`` token (end of name or before
        # the next ``_``), so e.g. job 372 does not match run ...5837262.
        token = re.compile(rf"_{re.escape(job_id)}(?:_|$)")

        def _belongs(s):
            recorded = s.get("job_id")
            if recorded is not None:
                return str(recorded) == job_id
            # legacy file without a recorded job_id: match the name token
            return bool(token.search(s.get("report_name") or ""))

        return [s for s in states if _belongs(s)]

    def _scope_states_to_local_launch(self, states):
        """Keep only progress states written by this session's local run.

        The results folder accumulates progress files across runs. States
        whose last update predates this session's local launch belong to an
        earlier run and are dropped. Without a launch this session (e.g.
        inspecting a folder with 'Refresh now'), all states pass.

        Parameters
        ----------
        states : list of dict
            The progress states read from the folder tree.

        Returns
        -------
        list of dict
        """
        from datetime import datetime, timedelta

        started = getattr(self, "_local_run_started_dt", None)
        if started is None:
            return states
        cutoff = started - timedelta(seconds=5)
        kept = []
        for s in states or []:
            stamp = s.get("updated") or s.get("started")
            try:
                if datetime.fromisoformat(stamp) >= cutoff:
                    kept.append(s)
            except (TypeError, ValueError):
                # unparsable timestamp: keep rather than hide
                kept.append(s)
        return kept

    # progress-state colors for the local-run chip (palette as _SLURM_COLORS)
    _LOCAL_STATE_COLORS = {
        "pending": "#9e9e9e",
        "running": "#1976d2",
        "done": "#2e7d32",
        "failed": "#c62828",
        "aborted": "#f9a825",
        "paused": "#1565c0",
    }

    # dataset-state precedence for merging per-rank aggregation views
    _DATASET_STATE_RANK = {
        "pending": 0,
        "running": 1,
        "aborted": 2,
        "failed": 2,
        "skipped": 3,
        "done": 3,
        "paused": 3,
    }

    def _merged_aggregation_state(self, states):
        """Merge the per-rank aggregation states into one, or None.

        In a multi-rank (SLURM) run each rank writes its own aggregation
        progress file and only advances the datasets it owns (round-robin),
        leaving the rest ``pending``. Reading the tree therefore yields several
        aggregation states with complementary, mostly-pending datasets lists.
        Combine them so the datasets list reflects every rank: for each dataset
        index keep the most-advanced state seen across ranks.

        Parameters
        ----------
        states : list of dict
            All progress states read from the run.

        Returns
        -------
        dict or None
            A single aggregation state with a merged datasets list, or None if
            there is no aggregation state.
        """
        agg_states = [s for s in states if s.get("kind") == "aggregation"]
        if not agg_states:
            return None
        if len(agg_states) == 1:
            return agg_states[0]
        rank = self._DATASET_STATE_RANK
        best = {}
        for s in agg_states:
            for d in s.get("datasets") or []:
                i = d.get("i")
                if i not in best or rank.get(d.get("state"), 0) > rank.get(
                    best[i].get("state"), 0
                ):
                    best[i] = d
        merged = dict(agg_states[0])
        merged["datasets"] = [best[i] for i in sorted(best)]
        return merged

    def _top_state(self, states):
        """The run's top-level state: the aggregation one, else the only one."""
        agg = self._merged_aggregation_state(states)
        if agg is not None:
            return agg
        return states[0] if states else None

    def _maybe_stop_monitor(self, slurm, states):
        """Stop polling once the run has reached a terminal state."""
        if slurm and slurm.get("status") in self._SLURM_TERMINAL:
            self._stop_monitor()
            return
        if self._monitor_local_folder:
            proc = self._local_process
            if proc is not None:
                # A run we launched this session: its process exit is the
                # authority on completion. Once it has exited, progress.json
                # is final (written before exit), so stop polling -- even if
                # the state is non-terminal because the process was killed or
                # crashed (e.g. OOM) without writing a terminal state.
                # Otherwise the monitor would poll forever after a kill.
                if proc.poll() is not None:
                    self._stop_monitor()
            else:
                # Attached to a folder we did not launch (Refresh now): no
                # process to consult, so rely on the progress state.
                top = self._top_state(states)
                if top is not None and top.get("state") in (
                    "done",
                    "failed",
                    "aborted",
                    "paused",
                ):
                    self._stop_monitor()

    def _update_confluence_link(self, top, states):
        """Show a clickable link to the run's Confluence report page.

        The URL is recorded in each run's ``progress.json`` (``report_url``)
        by the runner, so no live Confluence connection is needed. Prefers
        the top-level (aggregation) page, falling back to the first stage
        that recorded one. Hidden when the run is not documented to
        Confluence.

        Parameters
        ----------
        top : dict or None
            The run's top-level progress state.
        states : list of dict
            All progress states read this refresh.
        """
        url = (top or {}).get("report_url")
        if not url:
            url = next(
                (s.get("report_url") for s in states if s.get("report_url")),
                None,
            )
        if url:
            self.confluence_link_label.setText(
                f'Confluence report: <a href="{url}">{url}</a>'
            )
            self.confluence_link_label.setVisible(True)
        else:
            self.confluence_link_label.clear()
            self.confluence_link_label.setVisible(False)

    def _update_monitor_display(self, slurm, states):
        """Render the fused SLURM + multi-stage progress into the widgets."""
        states = states or []
        agg = self._merged_aggregation_state(states)
        singles = [s for s in states if s.get("kind") != "aggregation"]
        top = self._top_state(states)

        # --- Confluence report link ---
        self._update_confluence_link(top, states)

        # --- SLURM state chip (or local run state) ---
        if slurm and slurm.get("success"):
            status = slurm.get("status", "UNKNOWN")
            color = self._SLURM_COLORS.get(status, "#616161")
            text = f"Job state: {status}"
            details = slurm.get("details") or {}
            # fuse: SLURM says *why* it died, progress.json says *where*
            if status in self._SLURM_TERMINAL and status != "COMPLETED":
                where = self._active_stage_module_label(states)
                if where:
                    text += f" during {where}"
                extra = []
                if details.get("exit_code"):
                    extra.append(f"exit {details['exit_code']}")
                if details.get("max_rss"):
                    extra.append(f"MaxRSS {details['max_rss']}")
                if extra:
                    text += "  (" + ", ".join(extra) + ")"
            elif (
                status == "COMPLETED"
                and top is not None
                and top.get("state") == "paused"
            ):
                # intentional partial run: the stepwise boundary was reached
                text = "Job state: COMPLETED (paused at stepwise boundary)"
                color = "#1565c0"  # blue
            elif (
                status == "COMPLETED"
                and states
                and (self._overall_progress(agg, singles, states) < 0.999)
            ):
                # SLURM says the job finished cleanly, but the tracked progress
                # never reached 100%: the workflow stopped short (a killed step
                # whose batch script still exited 0, an early return, ...).
                # Flag it rather than showing a misleading green COMPLETED.
                where = self._active_stage_module_label(states)
                text = "Job state: COMPLETED but workflow unfinished"
                if where:
                    text += f" (stopped at {where})"
                color = "#f9a825"  # amber
            self.monitor_state_label.setText(text)
            self.monitor_state_label.setStyleSheet(
                "padding: 2px 8px; border-radius: 4px; color: white; "
                f"background-color: {color};"
            )
        elif self._monitor_local_folder:
            # fuse like the SLURM chip: the subprocess exit status is the
            # authority on whether the run is alive; progress.json on where
            # it got. A dead process with no terminal progress state means
            # the run died outside module execution (e.g. at startup).
            run_state = (top or {}).get("state", "-")
            proc = self._local_process
            rc = proc.poll() if proc is not None else None
            terminal = run_state in ("done", "failed", "aborted", "paused")
            if proc is not None and rc is not None and not terminal:
                if rc == 0:
                    text = "Local run: finished"
                    color = "#2e7d32"  # green
                else:
                    text = f"Local run: failed (exit {rc})"
                    color = "#c62828"  # red
            else:
                text = f"Local run: {run_state}"
                color = self._LOCAL_STATE_COLORS.get(run_state, "#616161")
            self.monitor_state_label.setText(text)
            self.monitor_state_label.setStyleSheet(
                "padding: 2px 8px; border-radius: 4px; color: white; "
                f"background-color: {color};"
            )
        else:
            self.monitor_state_label.setText("Job state: -")

        # --- overall bar ---
        self.overall_progress_bar.setValue(
            int(round(self._overall_progress(agg, singles, states) * 100))
        )

        # --- tree ---
        # The tree is rebuilt from scratch each refresh, which would otherwise
        # collapse everything (and reset to the "expand if running" default),
        # losing the expand/collapse state of someone investigating a stage.
        # Capture the current expansion (keyed by stable item ids) and reapply
        # it after the rebuild; genuinely new items keep the builder default.
        prev_expansion = self._collect_tree_expansion()
        self.module_tree.clear()
        if agg is not None:
            self.module_tree.setRootIsDecorated(True)
            self._populate_aggregation_tree(agg, singles)
        elif len(states) == 1:
            # plain single-dataset run: flat module list
            self.module_tree.setRootIsDecorated(False)
            for m in states[0].get("modules") or []:
                self.module_tree.addTopLevelItem(self._build_module_item(m))
        elif singles:
            # several stages but no top-level aggregation state (yet):
            # show each as its own collapsible group.
            self.module_tree.setRootIsDecorated(True)
            for s in self._sorted_singles(singles):
                self.module_tree.addTopLevelItem(self._build_stage_item(s))
        self._apply_tree_expansion(prev_expansion)

        # --- error details ---
        self._update_error_details(states, slurm)

    def _update_error_details(self, states, slurm=None):
        """Fill the error-details pane with failed modules' tracebacks.

        Error text comes from the progress states (recorded by the runner
        for local and cluster runs alike). For local runs, a failed module
        without a recorded error (runs from before the error was propagated
        into ``progress.json``) falls back to the traceback recorded in the
        run's ``WorkflowRunner.yaml``, and a run that died without any
        recorded module failure (import error, config error, ...) falls
        back to the tail of ``local_run.log``. A cluster job that SLURM
        ended (OOM kill, timeout, cancel) leaves no Python traceback at
        all, so the SLURM reason is shown instead.
        """
        texts = []
        for s in states or []:
            label = self._stage_label(s)
            report_name = s.get("report_name") or ""
            for m in s.get("modules") or []:
                # include branch sub-modules (nested one level)
                sub_modules = [
                    x
                    for g in m.get("subgroups") or []
                    for x in g.get("modules") or []
                ]
                for sub in [m] + sub_modules:
                    if sub.get("status") != "failed":
                        continue
                    header = (
                        f"[{label}] module {sub.get('i')}: "
                        f"{sub.get('name', '')}"
                    )
                    # isolate per module: one malformed entry (odd yaml,
                    # unreadable share, ...) must not blank the whole pane
                    try:
                        err = sub.get("error")
                        if not err and self._monitor_local_folder:
                            err = self._local_yaml_error(
                                report_name, sub.get("i"), sub.get("name")
                            )
                    except Exception as e:
                        logger.warning(
                            f"Could not collect error details for "
                            f"{header}: {e}"
                        )
                        err = f"(error details could not be collected: {e})"
                    if err:
                        texts.append(f"{header}\n{err}")
                    else:
                        texts.append(f"{header} (no error details recorded)")
        # a job SLURM ended (OOM kill, timeout, cancel) leaves no Python
        # traceback anywhere -- the kill is uncatchable -- so show the
        # SLURM reason with the module that was running
        if (
            not texts
            and slurm
            and slurm.get("success")
            and slurm.get("status") in self._SLURM_TERMINAL
            and slurm.get("status") != "COMPLETED"
        ):
            status = slurm.get("status")
            details = slurm.get("details") or {}
            msg = f"SLURM ended the job: {status}"
            where = self._active_stage_module_label(states)
            if where:
                msg += f" during {where}"
            extra = [
                f"{label} {value}"
                for label, value in (
                    ("exit", details.get("exit_code")),
                    ("MaxRSS", details.get("max_rss")),
                )
                if value
            ]
            if extra:
                msg += "  (" + ", ".join(extra) + ")"
            msg += (
                "\nA killed job leaves no Python traceback; see the SLURM "
                "error log in the results folder's logs/ directory."
            )
            if status == "OUT_OF_MEMORY":
                msg += (
                    "\nHint: increase 'Memory' in the cluster settings, or "
                    "reduce the module's memory footprint."
                )
            texts.append(msg)
        if not texts and self._monitor_local_folder:
            proc = getattr(self, "_local_process", None)
            rc = proc.poll() if proc is not None else None
            died = rc not in (None, 0)
            top_failed = bool(states) and (
                (self._top_state(states) or {}).get("state") == "failed"
            )
            if died or top_failed:
                note = ""
                if rc is not None and rc < 0:
                    note = (
                        f"The local run was killed by signal {-rc} "
                        "(often the operating system's out-of-memory "
                        "killer).\n"
                    )
                tail = self._read_log_tail(self._monitor_local_folder)
                if tail:
                    texts.append(
                        note
                        + "The run failed without a recorded module error; "
                        "tail of local_run.log:\n" + tail
                    )
                elif note:
                    texts.append(note.rstrip())
        text = "\n\n".join(texts)
        # only rewrite on change, so the user's scroll position survives
        # the 15 s refreshes
        if text != self.error_details_display.toPlainText():
            self.error_details_display.setPlainText(text)

    def _local_yaml_error(self, report_name, module_index, module_name):
        """A failed module's recorded error from a local WorkflowRunner.yaml.

        Locates the run folder by its report name under the monitored
        results folder (nested aggregation singles included) and returns the
        recorded traceback (or ``type: message``), or None.
        """
        if module_index is None or not report_name:
            return None
        root = self._monitor_local_folder
        run_dir = os.path.join(root, report_name)
        if not os.path.isdir(run_dir):
            run_dir = None
            for parent, dirs, _files in os.walk(root):
                if report_name in dirs:
                    run_dir = os.path.join(parent, report_name)
                    break
        if run_dir is None:
            return None
        fp = os.path.join(run_dir, "WorkflowRunner.yaml")
        try:
            with open(fp) as f:
                data = yaml.safe_load(f)
            entry = data["results"][f"{module_index:02d}_{module_name}"]
            err = entry.get("error")
            # the structured form records a dict; modules that merely set
            # success=False may leave a plain string (or only a message)
            if isinstance(err, dict):
                return err.get("traceback") or (
                    f"{err.get('type', 'Error')}: {err.get('message', '')}"
                )
            if err:
                return str(err)
            msg = entry.get("message")
            return str(msg) if msg else None
        except Exception as e:
            logger.debug(f"Could not read error details from {fp}: {e}")
            return None

    def _read_log_tail(self, folder, n_lines=40):
        """The last ``n_lines`` of ``local_run.log`` in ``folder``, or None."""
        log_path = os.path.join(folder, "local_run.log")
        try:
            with open(log_path, "r", errors="replace") as f:
                lines = f.readlines()
        except OSError:
            return None
        return "".join(lines[-n_lines:]).rstrip()

    # -- tree builders ------------------------------------------------------

    def _collect_tree_expansion(self):
        """Map each keyed tree item to whether it is currently expanded.

        Only collapsible items (the aggregation root and the stage groups)
        carry a key (in ``Qt.UserRole`` on column 0); module leaves do not.
        Used to preserve the user's expand/collapse across the per-refresh
        rebuild.

        Returns
        -------
        dict
            ``{key: bool}`` for every keyed item currently in the tree.
        """
        expanded = {}

        def walk(item):
            key = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
            if key is not None:
                expanded[key] = item.isExpanded()
            for j in range(item.childCount()):
                walk(item.child(j))

        for k in range(self.module_tree.topLevelItemCount()):
            walk(self.module_tree.topLevelItem(k))
        return expanded

    def _apply_tree_expansion(self, remembered):
        """Re-apply a remembered expansion map to the freshly built tree.

        Items whose key was seen before are restored to their remembered
        state; items new this refresh keep the builder's default (a running
        stage expands, the root expands), so first appearances still behave.

        Parameters
        ----------
        remembered : dict
            ``{key: bool}`` from :meth:`_collect_tree_expansion`.
        """
        if not remembered:
            return

        def walk(item):
            key = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
            if key in remembered:
                item.setExpanded(remembered[key])
            for j in range(item.childCount()):
                walk(item.child(j))

        for k in range(self.module_tree.topLevelItemCount()):
            walk(self.module_tree.topLevelItem(k))

    def _build_module_item(self, m):
        """A tree item for a module.

        A plain module is a leaf; a branch module (whose state carries
        ``subgroups``) expands into one collapsible group per branch plus a
        join group, each with its sub-module rows.
        """
        frac = m.get("fraction")
        pct = f"{frac * 100:.0f}" if isinstance(frac, (int, float)) else "-"
        elapsed = m.get("elapsed")
        el = f"{elapsed:.1f}s" if isinstance(elapsed, (int, float)) else "-"
        item = QtWidgets.QTreeWidgetItem(
            [
                str(m.get("i", "")),
                str(m.get("name", "")),
                str(m.get("status", "")),
                pct,
                el,
            ]
        )
        subgroups = m.get("subgroups")
        if subgroups:
            for g in subgroups:
                item.addChild(self._build_branch_group_item(m, g))
            item.setData(
                0,
                QtCore.Qt.ItemDataRole.UserRole,
                f"branch:{m.get('i')}",
            )
            item.setExpanded(m.get("status") == "running")
        return item

    def _build_branch_group_item(self, m, g):
        """A collapsible item for one branch (or the join) of a branch module."""
        mods = g.get("modules") or []
        if mods:
            gfrac = sum(
                (
                    1.0
                    if x.get("status") in ("done", "skipped")
                    else (x.get("fraction") or 0.0)
                )
                for x in mods
            ) / len(mods)
        else:
            gfrac = 0.0
        kind = g.get("kind", "branch")
        label = g.get("label", "")
        disp = "[join]" if kind == "join" else f"[branch] {label}"
        group_item = QtWidgets.QTreeWidgetItem(
            [
                "",
                disp,
                str(g.get("status", "")),
                f"{gfrac * 100:.0f}",
                "",
            ]
        )
        for x in mods:
            group_item.addChild(self._build_module_item(x))
        group_item.setData(
            0,
            QtCore.Qt.ItemDataRole.UserRole,
            f"branch:{m.get('i')}:{kind}:{label}",
        )
        group_item.setExpanded(g.get("status") == "running")
        return group_item

    def _stage_label(self, state):
        """A readable label for a stage, e.g. '[single 02] cell2'."""
        name = pwprogress.stage_name(state)
        if pwprogress.is_aggregation_stage(state):
            return f"[aggregation stage] {name}"
        idx = pwprogress.dataset_index(state)
        if idx is not None:
            return f"[single {idx:02d}] {name}"
        return name

    def _build_stage_item(self, state):
        """A collapsible tree item for one stage, with its modules as leaves."""
        frac = pwprogress.overall_fraction(state)
        parent = QtWidgets.QTreeWidgetItem(
            [
                "",
                self._stage_label(state),
                str(state.get("state", "")),
                f"{frac * 100:.0f}",
                "",
            ]
        )
        for m in state.get("modules") or []:
            parent.addChild(self._build_module_item(m))
        # stable key so expansion survives a refresh (keyed by dataset slot so
        # it carries over when a not-yet-started dataset becomes a live stage)
        parent.setData(
            0, QtCore.Qt.ItemDataRole.UserRole, self._stage_key(state)
        )
        # expand the stage that is currently running
        parent.setExpanded(state.get("state") == "running")
        return parent

    def _stage_key(self, state):
        """A stable expansion key for a stage: its dataset slot, or the
        aggregation-stage marker."""
        if pwprogress.is_aggregation_stage(state):
            return "aggstage"
        return f"ds:{pwprogress.dataset_index(state)}"

    def _sorted_singles(self, singles):
        """Order stages: single datasets by index, aggregation stage last."""

        def key(s):
            if pwprogress.is_aggregation_stage(s):
                return (1, 0)
            idx = pwprogress.dataset_index(s)
            return (0, idx if idx is not None else 9999)

        return sorted(singles, key=key)

    def _populate_aggregation_tree(self, agg, singles):
        """Build the aggregation root with one child per stage."""
        datasets = agg.get("datasets") or []
        n_done = sum(
            1
            for d in datasets
            if d.get("state") in ("done", "skipped", "paused")
        )
        root = QtWidgets.QTreeWidgetItem(
            [
                "",
                f"[Aggregation] {pwprogress.stage_name(agg)} "
                f"- datasets {n_done}/{len(datasets)}",
                str(agg.get("state", "")),
                f"{pwprogress.overall_fraction(agg) * 100:.0f}",
                "",
            ]
        )
        root.setData(0, QtCore.Qt.ItemDataRole.UserRole, "root")
        # map dataset index -> its single stage (if it has started)
        idx_map = {}
        for s in singles:
            if pwprogress.is_aggregation_stage(s):
                continue
            di = pwprogress.dataset_index(s)
            if di is not None:
                idx_map[di] = s

        # one child per dataset slot, so not-yet-started datasets show too
        for d in datasets:
            di = d.get("i")
            s = idx_map.get(di)
            if s is not None:
                root.addChild(self._build_stage_item(s))
            else:
                tag = d.get("tag") or "(no tag)"
                placeholder = QtWidgets.QTreeWidgetItem(
                    [
                        str(di),
                        f"[single {di:02d}] {tag}",
                        str(d.get("state", "")),
                        "0",
                        "",
                    ]
                )
                # same key scheme as a live stage, so expansion carries over
                # when this dataset starts running
                placeholder.setData(
                    0, QtCore.Qt.ItemDataRole.UserRole, f"ds:{di}"
                )
                root.addChild(placeholder)

        # the aggregation stage (runs after all singles)
        agg_stage = next(
            (s for s in singles if pwprogress.is_aggregation_stage(s)), None
        )
        if agg_stage is not None:
            root.addChild(self._build_stage_item(agg_stage))

        self.module_tree.addTopLevelItem(root)
        root.setExpanded(True)

    def _overall_progress(self, agg, singles, states):
        """A single 0..1 completion fraction across all stages."""
        if agg is None:
            if not states:
                return 0.0
            return sum(pwprogress.overall_fraction(s) for s in states) / len(
                states
            )
        datasets = agg.get("datasets") or []
        n = len(datasets)
        if n == 0:
            return pwprogress.overall_fraction(agg)
        idx_map = {}
        for s in singles:
            if pwprogress.is_aggregation_stage(s):
                continue
            di = pwprogress.dataset_index(s)
            if di is not None:
                idx_map[di] = s
        # sum of per-dataset fractions (done=1, running=its single's fraction)
        single_sum = 0.0
        for d in datasets:
            st = d.get("state")
            if st in ("done", "skipped"):
                single_sum += 1.0
            elif st in ("running", "paused") and d.get("i") in idx_map:
                # paused (stepwise) datasets count their partial fraction
                single_sum += pwprogress.overall_fraction(idx_map[d["i"]])
        agg_stage = next(
            (s for s in singles if pwprogress.is_aggregation_stage(s)), None
        )
        if agg_stage is not None:
            return (single_sum + pwprogress.overall_fraction(agg_stage)) / (
                n + 1
            )
        return single_sum / n

    def _active_stage_module_label(self, states):
        """Label the module running now (across stages), for failure fusion."""
        for s in states:
            if s.get("kind") == "aggregation":
                continue
            cur = s.get("current")
            modules = s.get("modules") or []
            if (
                cur is not None
                and 0 <= cur < len(modules)
                and modules[cur].get("status") == "running"
            ):
                return (
                    f"{self._stage_label(s)} module "
                    f"{cur + 1}/{s.get('total')} "
                    f"{modules[cur].get('name', '')}"
                )
        return ""

    def _dataset_movie_paths(self):
        """Local (un-host-converted) movie paths named by the current GUI.

        Collected the same way :meth:`create_python_script` builds the
        ``datasets`` dict, so the bound directories match the script. Single
        Workflow auto-detect / no-input modes return an empty list (their
        inputs are discovered under the already-bound results folder).

        Returns
        -------
        list of str
            Movie file paths, in first-seen order.
        """
        if self.workflow_type.currentIndex() == 0:  # Single Workflow
            if self.files_mode_combo.currentIndex() != 0:
                return []  # 1 = auto-detect, 2 = no input files
            paths = []
            for row in range(self.files_table.rowCount()):
                path_item = self.files_table.item(row, 1)
                if path_item and path_item.text():
                    paths.append(path_item.text())
            return paths
        # Aggregation / Investigation: tree file_paths
        return [
            fp
            for dataset in self.tree_data["datasets"]
            for channel in self.tree_data["channels"]
            if (fp := self.tree_data["file_paths"][dataset].get(channel, ""))
        ]

    def _input_data_bind_dirs(self, host_cluster):
        """Host-side directories of every external input file the run reads.

        A cluster run executes ``start_workflow.py`` INSIDE an Apptainer
        image, which only sees host paths that are explicitly ``--bind``-ed.
        Besides the movies, a workflow may read other data files named in
        module parameters -- a 3D-calibration YAML, a mask, a SPINNA
        structures file, ... -- plus the picasso-config and z-calibration
        files from ``CONFIG['PicassoParameters']`` -- all living outside the
        (already-bound) results folder. Each one's directory must be bound or
        the containerized module fails with ``FileNotFoundError``. Return the
        host-converted parent directory of every such input (first-seen order,
        de-duplicated) so the caller can add them to the ``--bind`` list.

        Movies are always included (they are the primary input, so this also
        covers data mounted only on the run host). Path-like module-parameter
        values are included only when they exist on the generating machine, so
        a relative output filename (e.g. ``locs.hdf5``) or a typo never
        becomes an ``--bind`` of a non-existent directory (which Apptainer
        rejects); skipped ones are logged.

        Parameters
        ----------
        host_cluster : str or None
            Passed to the path parser to convert local paths for the run host.

        Returns
        -------
        list of str
            Host-side input directories, in first-seen order, de-duplicated.
        """
        exts = (".yaml", ".hdf5", ".h5", ".tif", ".png", ".jpg")

        def collect_path_likes(value, out):
            """Append path-like string leaves of ``value`` (recursive)."""
            if isinstance(value, str):
                if "/" in value or "\\" in value or value.endswith(exts):
                    out.append(value)
            elif isinstance(value, dict):
                for v in value.values():
                    collect_path_likes(v, out)
            elif isinstance(value, (list, tuple)):
                for v in value:
                    collect_path_likes(v, out)

        def strip_quotes(path):
            if len(path) >= 2 and path[0] in "'\"" and path[-1] == path[0]:
                return path[1:-1]
            return path

        dirs = []

        def add_dir(path):
            host = self.pathparser.convert_path(path, host_cluster)
            parent = os.path.dirname(host.rstrip("/"))
            if parent and parent not in dirs:
                dirs.append(parent)

        # Movies: bound unconditionally.
        for path in self._dataset_movie_paths():
            path = strip_quotes(path)
            if path:
                add_dir(path)

        # Other path-like module parameters: bound only if present locally.
        aux_paths = []
        for modules in (
            self.single_workflow_modules,
            self.aggregation_workflow_modules,
        ):
            for _name, params in modules or []:
                collect_path_likes(params, aux_paths)
        for path in aux_paths:
            path = strip_quotes(path)
            if not path:
                continue
            if os.path.exists(path):
                add_dir(path)
            else:
                logger.debug(
                    f"input path not found locally; not binding: {path}"
                )

        # The picasso-config and z-calibration files come from CONFIG
        # (PicassoParameters), NOT module parameters, so they were never
        # collected -- the gap behind a cryptic cluster-side FileNotFoundError
        # on the picasso-config. Bind them through the SAME exists-locally gate
        # as the inputs above: a stale/typo'd default (e.g. a leftover macOS
        # /Volumes path) must NOT be bound, or Apptainer would reject the
        # non-existent --bind and fail the whole job -- even a run that never
        # reads the picasso-config. (isinstance dict guards a malformed config.)
        picasso_params = CONFIG.get("PicassoParameters")
        if isinstance(picasso_params, dict):
            for key in ("config", "zcalibrations"):
                cfg_path = picasso_params.get(key)
                if not isinstance(cfg_path, str):
                    continue
                cfg_path = strip_quotes(cfg_path.strip())
                if cfg_path and os.path.exists(cfg_path):
                    add_dir(cfg_path)
        return dirs

    def assemble_slurm_scripts(self):
        host_cluster = str(self.cluster_host_combo.currentText())  # "hpcl8XXX"
        login_node = CONFIG.get("SlurmLoginNodes", {})[
            host_cluster
        ]  # hpcl8001
        # print(f"'{host_cluster}', '{login_node}'")

        results_folder_local = self.results_folder_display.text()
        if (
            results_folder_local[0] == "'" and results_folder_local[-1] == "'"
        ) or (
            results_folder_local[0] == '"' and results_folder_local[-1] == '"'
        ):
            results_folder_local = results_folder_local[1:-1]
        if not os.path.exists(results_folder_local):
            os.makedirs(results_folder_local)
        # SLURM opens the --output/--error files at job launch and does NOT
        # create their parent directory; a missing logs/ dir means the job's
        # stdout/stderr (the only place a traceback / OOM message lands) are
        # lost. The results folder is on the cluster-shared filesystem, so
        # creating it here makes it exist for the job.
        os.makedirs(os.path.join(results_folder_local, "logs"), exist_ok=True)
        self.slurm_communicator = self._ensure_slurm_communicator(host_cluster)
        # Pre-flight: verify SSH works before assembling/submitting, so a
        # bad connection fails here with guidance rather than cryptically
        # later. On failure, offer the SSH-setup dialog and re-test; abort if
        # the user declines or it still does not work. The message names the
        # actual login node dialed (not the cluster key) and includes the ssh
        # error, so the user is not sent down the wrong path.
        ok, detail = self._run_ssh(
            f"Connecting to login node {login_node}",
            lambda: self._login_node_probe(self.slurm_communicator),
        )
        if not ok:
            msg = (
                f"Could not connect to login node '{login_node}' "
                f"(cluster '{host_cluster}') over SSH."
            )
            if detail:
                msg += f"\n\nSSH said:\n{detail}"
            msg += (
                "\n\nOpen the SSH setup dialog to configure and test the "
                "connection?"
            )
            reply = QtWidgets.QMessageBox.question(
                self,
                "Cannot reach the login node",
                msg,
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
            )
            if reply != QtWidgets.QMessageBox.StandardButton.Yes:
                return None, None  # declined -- abort without re-probing
            # Pre-fill the dialog with the login node for the SELECTED cluster
            # (not the config's first/placeholder node), and save back to that
            # cluster KEY rather than creating a hostname-keyed entry.
            self.on_configure_ssh(
                default_host=login_node, default_label=host_cluster or None
            )
            host_cluster = str(self.cluster_host_combo.currentText())
            if host_cluster not in CONFIG.get("SlurmLoginNodes", {}):
                QtWidgets.QMessageBox.warning(
                    self,
                    "SSH connection failed",
                    "No reachable login node is configured. "
                    "Submission aborted.",
                )
                return None, None
            login_node = CONFIG.get("SlurmLoginNodes", {})[host_cluster]
            self.slurm_communicator = self._ensure_slurm_communicator(
                host_cluster
            )
            ok, detail = self._run_ssh(
                f"Connecting to login node {login_node}",
                lambda: self._login_node_probe(self.slurm_communicator),
            )
            if not ok:
                msg = (
                    f"The SSH connection to login node '{login_node}' "
                    f"(cluster '{host_cluster}') still fails."
                )
                if detail:
                    msg += f"\n\nSSH said:\n{detail}"
                msg += "\n\nSubmission aborted."
                QtWidgets.QMessageBox.warning(
                    self, "SSH connection failed", msg
                )
                return None, None
        # Host-dependent remote paths: computed AFTER the pre-flight, which may
        # have switched host_cluster, so the monitor polls the right folder.
        results_folder_host = self.pathparser.convert_path(
            results_folder_local, host_cluster
        )
        # remember where to poll progress.json / drop the abort flag
        self._monitor_remote_folder = results_folder_host
        self._monitor_local_folder = None
        # exposed for the submission summary / log below
        username = self.slurm_communicator.username
        ssh_key_path = self.slurm_communicator.ssh_key_path

        scriptname = "start_workflow.py"
        python_script_path = self.create_python_script(
            host_cluster, login_node, scriptname
        )
        if python_script_path is None:
            # Script generation was refused (validation error, or an
            # Investigation workflow which the GUI cannot generate yet);
            # create_python_script already told the user why. Abort rather
            # than assembling / submitting a job for a missing script.
            return None, None

        # Use the results folder's last directory as a meaningful job name
        # (falls back to "mypwjob" if it cannot be determined). Sanitize to
        # SLURM-safe characters: keep [A-Za-z0-9._-], collapse any run of
        # other characters (e.g. whitespace) into a single underscore.
        job_name = os.path.basename(os.path.normpath(results_folder_local))
        job_name = re.sub(r"[^A-Za-z0-9._-]+", "_", job_name).strip("_")
        if job_name in ("", "."):
            job_name = "mypwjob"
        slurm_options = {
            "nodes": self.cluster_nodes_spin.value(),
            # One task (rank) per node, each with cpus-per-task cores. This
            # makes `srun` launch exactly #nodes ranks, so SLURM_NTASKS equals
            # the node count and picasso-workflow distributes the single
            # workflows across the nodes (one rank per node).
            "ntasks-per-node": 1,
            "cpus-per-task": self.cluster_cores_spin.value(),
            "mem": self.cluster_memory_edit.text(),
            "time": self.cluster_timeout_edit.text(),
            # "mail-type": "ALL",
            # "mail-user": f"{username}@biochem.mpg.de",
        }
        if (email := self.slurm_email_edit.text().strip()) != "":
            slurm_options["mail-user"] = email
            slurm_options["mail-type"] = "ALL"

        # Target a specific partition/queue when chosen. GPU nodes usually
        # require it, so a --gres=gpu request lands nowhere without it. Empty
        # -> omit, letting SLURM use its default partition.
        partition = self.cluster_partition_combo.currentText().strip()
        if partition:
            slurm_options["partition"] = partition

        # Request GPUs only when asked for (--gres=gpu:N)
        n_gpus = self.cluster_gpus_spin.value()
        if n_gpus > 0:
            slurm_options["gres"] = f"gpu:{n_gpus}"

        # use_pw_mod = self.cluster_use_module.isChecked()

        # Modules to `module load` come from the Run tab's field
        # (space-separated); an empty field loads nothing.
        modules = self.cluster_modules_edit.text().split()

        # Resolve the Apptainer image. The GUI cluster path always runs the
        # workflow INSIDE an image (so the cluster matches the GUI's version),
        # so an image must be resolvable: a bare filename is joined onto the
        # configured shared folder; an absolute path is used as-is. Refuse
        # (rather than silently falling back to the host conda env) when none
        # can be formed -- e.g. an "unknown" GUI version left the default blank
        # and the user picked nothing.
        image_dir, apptainer_module, bind_paths = self._apptainer_config(
            host_cluster
        )
        # Resolve the typed/selected image the same way the admin Test-runs tab
        # does (shared helper): absolute path as-is, else joined onto image_dir.
        image_path = resolve_cluster_image_path(
            self.cluster_image_combo.currentText(), image_dir
        )
        if not image_path:
            QtWidgets.QMessageBox.warning(
                self,
                "No Apptainer image selected",
                "The cluster run needs an Apptainer image (the GUI path runs "
                "the workflow inside one so the cluster matches the GUI's "
                "version). Pick one from the 'Apptainer image' dropdown "
                "(click 'List' to see what is on the shared folder) or type "
                "its filename, and set ClusterApptainer.image_dir in "
                "config.yaml.",
            )
            return None, None

        # Always bind the results folder: the generated start_workflow.py lives
        # there, it is the job's CWD, and outputs are written there. Without it
        # a results folder on a mount not listed in ClusterApptainer.bind_paths
        # would be invisible inside the container and the job would fail to even
        # open the script. Skip if an existing bind already covers it. (The
        # cluster-submit worker guards the same invariant.)
        results_bind = results_folder_host.rstrip("/")
        if results_bind and not any(
            results_bind == b.rstrip("/")
            or results_bind.startswith(b.rstrip("/") + "/")
            for b in bind_paths
        ):
            bind_paths = bind_paths + [results_bind]

        # Also bind every directory that holds an input the run reads (the
        # dataset movies plus any data file named in a module parameter, e.g.
        # a 3D-calibration YAML or a mask). These live outside the results
        # folder, so without an explicit bind they are invisible inside the
        # Apptainer container and the module fails with FileNotFoundError. Use
        # the same "skip if already covered" rule as the results bind.
        for input_bind in self._input_data_bind_dirs(host_cluster):
            input_bind = input_bind.rstrip("/")
            if input_bind and not any(
                input_bind == b.rstrip("/")
                or input_bind.startswith(b.rstrip("/") + "/")
                for b in bind_paths
            ):
                bind_paths = bind_paths + [input_bind]

        cpu_only = self.cluster_cpu_only_check.isChecked()
        commands = self.slurm_communicator.assemble_slurm_commands(
            host_cluster,
            scriptname=scriptname,
            modules=modules,
            faulthandler=self.cluster_faulthandler_check.isChecked(),
            cpu_only=cpu_only,
            image_path=image_path,
            bind_paths=bind_paths,
            apptainer_module=apptainer_module,
            # --nv exposes the host GPU driver; pointless (and contradictory)
            # when CPU-only hides every GPU via CUDA_VISIBLE_DEVICES="".
            use_nv=n_gpus > 0 and not cpu_only,
        )
        script_content = self.slurm_communicator.create_slurm_script(
            job_name,
            commands,
            slurm_options=slurm_options,
            # %j is the job id (the correct token for a non-array job; %A is
            # the array-master id, which only coincides with %j by accident).
            output_file=f"{results_folder_host}/logs/%j.log",
            error_file=f"{results_folder_host}/logs/%j_err.log",
            working_directory=results_folder_host,
        )
        script_path = self.slurm_communicator.write_slurm_script(
            script_content, results_folder_local
        )

        # Persist the exact configuration that is about to be submitted to
        # the cluster. We log it twice: once via the logger (the same file
        # all the workflow-config edits land in) and once as a sibling
        # YAML next to the generated scripts so the run folder is
        # self-describing if the logfile is later rotated/lost.
        submission_summary = {
            "host_cluster": host_cluster,
            "login_node": login_node,
            "username": username,
            "ssh_key_path": ssh_key_path,
            "results_folder_local": results_folder_local,
            "results_folder_host": results_folder_host,
            "job_name": job_name,
            "slurm_options": slurm_options,
            "apptainer": {
                "image_path": image_path,
                "module": apptainer_module,
                "bind_paths": bind_paths,
                "nv": n_gpus > 0 and not cpu_only,
            },
            "scriptname": scriptname,
            "python_script_path": python_script_path,
            "slurm_script_path": (
                script_path
                if isinstance(script_path, str)
                else str(script_path)
            ),
            "workflow_config": {
                "files": self._files_config_snapshot(),
                "modules": self._modules_config_snapshot(),
            },
        }
        logger.info(
            f"SLURM submission prepared: host={host_cluster} "
            f"login={login_node} user={username} "
            f"job={job_name} "
            f"results_folder={results_folder_local} "
            f"slurm_options={slurm_options}"
        )
        logger.info(
            "SLURM submission configuration:\n"
            + yaml.safe_dump(submission_summary, sort_keys=False)
        )
        logger.debug(
            "Generated start_workflow.py content:\n"
            + _read_text_safe(python_script_path)
        )
        logger.debug("Generated SLURM script content:\n" + script_content)
        # Sidecar file inside the run folder. Best-effort: if the disk
        # write fails we have already logged the same info above.
        try:
            sidecar = os.path.join(
                results_folder_local, "slurm_submission_config.yaml"
            )
            with open(sidecar, "w", newline="\n") as f:
                yaml.safe_dump(submission_summary, f, sort_keys=False)
            logger.info(f"Wrote SLURM submission config to {sidecar}")
        except OSError as exc:
            logger.warning(
                f"Could not write slurm_submission_config.yaml: {exc}"
            )

        return host_cluster, script_path

    def start_slurm(self):
        """"""
        logger.info("start_slurm: assembling SLURM scripts")
        host_cluster, script_path = self.assemble_slurm_scripts()
        if script_path is None:
            # Script assembly was refused (validation / Investigation); the
            # user was already told. Do not submit a job for a missing script.
            return
        logger.info(
            f"start_slurm: submitting job to {host_cluster} "
            f"using script {script_path}"
        )
        result = self._run_ssh(
            "Submitting job to login node",
            lambda: self.slurm_communicator.submit_job(
                script_path, host_cluster, additional_options=None
            ),
        )
        logger.info(
            f"start_slurm: submission result success={result['success']} "
            f"job_id={result.get('job_id')} "
            f"stdout={result.get('stdout', '').strip()!r} "
            f"stderr={result.get('stderr', '').strip()!r}"
        )

        # Store and display job ID
        if result["success"] and result["job_id"]:
            self.job_id_input.setText(str(result["job_id"]))
            self.error_details_display.clear()
            self.job_info_display.append(
                f"Job submitted successfully!\nJob ID: {result['job_id']}"
            )
            # cluster run -> poll the remote progress.json, not a local one
            self._monitor_local_folder = None
            self._start_monitor()
            # print(f"Starting SLURM on Cluster - Job ID: {result['job_id']}")
        else:
            self.job_info_display.append(
                f"Job submission failed!\n{result['stderr']}"
            )
            print("Failed to start SLURM on Cluster")

    def _suggest_cluster_resources(self):
        """Estimate and prefill memory / #nodes / #GPUs for the loaded workflow.

        Reads the current module lists and the input localization files
        (metadata only) and sizes the SLURM request via
        :mod:`picasso_workflow.resource_estimation` -- the "from an established
        workflow" counterpart to the wizard's estimate (e.g. re-run it after
        changing inputs). Never drops below the config defaults.
        """
        import html as _html

        from picasso_workflow import manual_to_workflow as mtw
        from picasso_workflow import resource_estimation as re_

        # Single Workflow is index 0; Aggregation (1) and Investigation (2) are
        # both tree-based (datasets * channels) -> treat anything but 0 as such.
        is_agg = self.workflow_type.currentIndex() != 0
        if is_agg:
            paths = [
                p
                for chans in (self.tree_data.get("file_paths") or {}).values()
                for p in chans.values()
                if p
            ]
            n_channels = len(self.tree_data.get("channels") or []) or 1
            single_modules = self.single_workflow_modules
            agg_modules = self.aggregation_workflow_modules
        else:
            paths = [p for p in self._dataset_movie_paths() if p]
            n_channels = 1
            single_modules = self.single_workflow_modules
            agg_modules = []

        # pixelsize from the first module that carries a literal one (a $$map
        # tuple isn't a number -> skip, which just drops the render term).
        pixelsize = None
        for _name, params in single_modules or []:
            val = params.get("pixelsize") if isinstance(params, dict) else None
            try:
                pixelsize = float(val)
                break
            except (TypeError, ValueError):
                continue

        QtWidgets.QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
        try:
            est = mtw.estimate_resources_for_paths(
                single_modules,
                agg_modules,
                paths,
                is_aggregation=is_agg,
                n_channels=n_channels,
                pixelsize=pixelsize,
                slurm_default=CONFIG.get("SlurmDefault", {}),
            )
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.cluster_memory_edit.setText(re_.format_mem_gb(est.memory_gb))
        self.cluster_nodes_spin.setValue(est.nodes)
        self.cluster_gpus_spin.setValue(est.gpus)
        body = "<br>".join("• " + _html.escape(n) for n in est.notes)
        self._update_message_box(
            "Suggested resources",
            f"Prefilled: <b>{est.memory_gb} GB</b>, <b>{est.nodes}</b> "
            f"node(s), <b>{est.gpus}</b> GPU(s).<br><br>{body}",
        )

    def estimate_start(self):
        host_cluster, script_path = self.assemble_slurm_scripts()
        if script_path is None:
            # Script assembly was refused (validation / Investigation); the
            # user was already told. Nothing to estimate.
            return
        result = self._run_ssh(
            "Estimating start time on login node",
            lambda: self.slurm_communicator.submit_job(
                script_path, host_cluster, additional_options=["--test-only"]
            ),
        )

        self.job_info_display.append(
            f"Job start estimation:\n{str(result['stderr'])}"
        )
        # # Store and display job ID
        # if result["success"] and result["job_id"]:
        #     self.job_id_input.setText(str(result["job_id"]))
        #     self.job_info_display.append(
        #         f"Job submitted successfully!\nJob ID: {result['job_id']}"
        #     )
        #     # print(f"Starting SLURM on Cluster - Job ID: {result['job_id']}")
        # else:
        #     self.job_info_display.append(
        #         f"Job submission failed!\n{result['stderr']}"
        #     )
        #     print("Failed to start SLURM on Cluster")

    def start_locally(self):
        """Run the workflow locally as a subprocess and monitor its progress.

        Generates the same ``start_workflow.py`` used for cluster runs, then
        launches it with the current interpreter in the results folder and
        points the live monitor at the local ``progress.json``.
        """
        # Enforce the site-wide policy here too (not just by disabling the
        # button), so no code path or shortcut can start a local run when an
        # admin has set AllowLocalExecution: false in the all-users config.
        if not allow_local_execution():
            self.job_info_display.append(
                "Local execution is disabled by the site-wide configuration "
                "(AllowLocalExecution: false). Run this workflow on the "
                "cluster instead."
            )
            return

        # one local run at a time: a second process would race the first on
        # the same result folder and progress tree
        proc = getattr(self, "_local_process", None)
        if proc is not None and proc.poll() is None:
            self.job_info_display.append(
                f"A local run is already active (PID {proc.pid}); "
                "stop or kill it first."
            )
            return

        results_folder = self.results_folder_display.text().strip()
        for q in ('"', "'"):
            if results_folder[:1] == q and results_folder[-1:] == q:
                results_folder = results_folder[1:-1]
        if not results_folder:
            self.job_info_display.append(
                "Error: set a results folder before running locally."
            )
            return
        if not os.path.exists(results_folder):
            os.makedirs(results_folder)

        try:
            script_path = self.create_python_script(None, None)
        except Exception as e:
            self.job_info_display.append(
                f"Could not generate the workflow script:\n{e}"
            )
            logger.error(traceback.format_exc())
            return

        if script_path is None:
            # A None return (not an exception) means generation was refused
            # (validation / Investigation); the user was already told. Do not
            # create a log or launch a subprocess on a missing script.
            return

        # clear any stale abort flag from a previous run in this folder
        pwprogress.clear_abort(results_folder)
        log_path = os.path.join(results_folder, "local_run.log")
        # release the previous run's log handle before reusing the file
        old_logfile = getattr(self, "_local_logfile", None)
        if old_logfile is not None:
            try:
                old_logfile.close()
            except OSError:
                pass
        try:
            self._local_logfile = open(log_path, "w")
            self._local_process = subprocess.Popen(
                [sys.executable, script_path],
                cwd=results_folder,
                stdout=self._local_logfile,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PWD": results_folder},
            )
        except Exception as e:
            self.job_info_display.append(f"Failed to launch local run:\n{e}")
            logger.error(traceback.format_exc())
            return

        self.error_details_display.clear()
        self.job_info_display.append(
            f"Started local workflow (PID {self._local_process.pid}).\n"
            f"Logging to {log_path}"
        )
        # local run -> poll the local progress.json tree, not the cluster;
        # the launch time scopes the polled states to this run. Clear any
        # stale cluster Job-ID so the next refresh does not flip the monitor
        # back to cluster mode (the live-process guard in
        # _resolve_monitor_target also covers the running window).
        from datetime import datetime

        self.job_id_input.clear()
        self._local_run_started_dt = datetime.now()
        self._monitor_local_folder = results_folder
        self._start_monitor()

    def on_stop_local_run(self):
        """Request a graceful stop of the local run (abort flag only).

        The workflow finishes the current module, saves its state and exits
        cleanly at the next module boundary; the run can then be continued
        with the resume option.
        """
        folder = getattr(self, "_monitor_local_folder", None)
        if not folder:
            self.job_info_display.append("No local run to stop.")
            return
        pwprogress.request_abort(folder)
        self.job_info_display.append(
            "Abort requested; the local run stops cleanly after the "
            "current module."
        )

    def on_kill_local_run(self):
        """Terminate the local workflow subprocess immediately."""
        proc = getattr(self, "_local_process", None)
        if proc is None or proc.poll() is not None:
            self.job_info_display.append("No running local process to kill.")
            return
        # drop the abort flag too, so any worker the script spawned also
        # stops instead of orphaning
        folder = getattr(self, "_monitor_local_folder", None)
        if folder:
            pwprogress.request_abort(folder)
        proc.terminate()
        self.job_info_display.append(f"Terminated local run (PID {proc.pid}).")
        # termination is asynchronous; refresh the badge once it had time
        # to exit
        QtCore.QTimer.singleShot(1500, self._refresh_monitor)

    def on_show_local_log(self):
        """Append the tail of the local run's log to the run information."""
        folder = getattr(self, "_monitor_local_folder", None)
        if not folder:
            folder = self.results_folder_display.text().strip()
            for q in ('"', "'"):
                if folder[:1] == q and folder[-1:] == q:
                    folder = folder[1:-1]
        if not folder:
            self.job_info_display.append("No results folder set.")
            return
        log_path = os.path.join(folder, "local_run.log")
        tail = self._read_log_tail(folder)
        if tail is None:
            self.job_info_display.append(f"Could not read {log_path}")
            return
        self.job_info_display.append(
            f"--- tail of {log_path} ---\n{tail or '(log is empty)'}"
        )

    def on_cancel_job(self):
        """Cancel the current run (graceful abort, then hard cancel).

        For a local run this requests a graceful stop via the abort flag and
        terminates the subprocess. For a cluster run it drops the abort flag
        in the remote run folder (so the workflow stops cleanly at the next
        module boundary) and also issues ``scancel``.
        """
        # local run: abort flag + terminate the subprocess
        if getattr(self, "_monitor_local_folder", None):
            pwprogress.request_abort(self._monitor_local_folder)
            proc = getattr(self, "_local_process", None)
            if proc is not None and proc.poll() is None:
                proc.terminate()
            self.job_info_display.append(
                "Requested graceful abort of the local run."
            )
            return

        if (
            not hasattr(self, "slurm_communicator")
            or self.slurm_communicator is None
        ):
            self.job_info_display.append(
                "Error: Not connected to SLURM cluster.\nPlease submit a job first."
            )
            return

        job_id = self.job_id_input.text().strip()
        if not job_id:
            self.job_info_display.append(
                "Error: No job ID specified.\nPlease enter a job ID."
            )
            return

        # request a graceful stop first, so the workflow can finish the
        # current module and write a clean terminal state before scancel.
        remote_folder = getattr(self, "_monitor_remote_folder", None)
        if remote_folder:
            try:
                self.slurm_communicator.write_abort_flag(remote_folder)
                self.job_info_display.append(
                    "Requested graceful abort (abort.flag written)."
                )
            except Exception as e:
                logger.debug(f"could not write remote abort flag: {e}")

        try:
            job_id_int = int(job_id)
            result = self._run_ssh(
                "Cancelling job on login node",
                lambda: self.slurm_communicator.cancel_job(job_id_int),
            )

            if result["success"]:
                self.job_info_display.append(
                    f"Job {job_id} cancelled successfully."
                )
            else:
                self.job_info_display.append(
                    f"Failed to cancel job {job_id}:\n{result['stderr']}"
                )
        except ValueError:
            self.job_info_display.append(
                f"Error: Invalid job ID '{job_id}'. Must be a number."
            )

    def on_show_job_status(self):
        """Display the status of the current SLURM job."""
        if (
            not hasattr(self, "slurm_communicator")
            or self.slurm_communicator is None
        ):
            self.job_info_display.append(
                "Error: Not connected to SLURM cluster.\nPlease submit a job first."
            )
            return

        job_id = self.job_id_input.text().strip()
        if not job_id:
            self.job_info_display.append(
                "Error: No job ID specified.\nPlease enter a job ID."
            )
            return

        try:
            job_id_int = int(job_id)
            result = self._run_ssh(
                "Querying job status",
                lambda: self.slurm_communicator.get_job_status(job_id_int),
            )

            if result["success"]:
                self.job_info_display.append(f"\n=== Job {job_id} Status ===")
                self.job_info_display.append(f"Status: {result['status']}")
                if result["details"]:
                    self.job_info_display.append("Details:")
                    for key, value in result["details"].items():
                        if value:  # Only show non-empty values
                            self.job_info_display.append(f"  {key}: {value}")
            else:
                self.job_info_display.append(
                    f"Failed to get status for job {job_id}:\n{result.get('error', 'Unknown error')}"
                )
        except ValueError:
            self.job_info_display.append(
                f"Error: Invalid job ID '{job_id}'. Must be a number."
            )

    def on_list_jobs(self):
        """List all SLURM jobs for the current user."""
        if (
            not hasattr(self, "slurm_communicator")
            or self.slurm_communicator is None
        ):
            self.job_info_display.append(
                "Error: Not connected to SLURM cluster.\nPlease submit a job first."
            )
            return

        result = self._run_ssh(
            "Listing jobs on login node",
            self.slurm_communicator.list_jobs,
        )

        if result["success"]:
            jobs = result.get("jobs", [])
            if jobs:
                self.job_info_display.append("\n=== Your SLURM Jobs ===")
                self.job_info_display.append(
                    f"{'Job ID':<10} {'Status':<12} {'Name':<20} {'Time':<10}"
                )
                self.job_info_display.append("-" * 52)
                for job in jobs:
                    job_id = job.get("job_id", "N/A")
                    status = job.get("status", "N/A")
                    name = job.get("job_name", "N/A")
                    time = job.get("time", "N/A")
                    self.job_info_display.append(
                        f"{job_id:<10} {status:<12} {name:<20} {time:<10}"
                    )
            else:
                self.job_info_display.append("No jobs found for current user.")
        else:
            self.job_info_display.append(
                f"Failed to list jobs:\n{result.get('error', 'Unknown error')}"
            )

    def on_show_queue_info(self):
        """Display SLURM queue/partition information."""
        if (
            not hasattr(self, "slurm_communicator")
            or self.slurm_communicator is None
        ):
            self.job_info_display.append(
                "Error: Not connected to SLURM cluster.\nPlease submit a job first."
            )
            return

        result = self._run_ssh(
            "Querying queue information",
            self.slurm_communicator.get_queue_info,
        )

        if result["success"]:
            partitions = result.get("partitions", [])
            if partitions:
                self.job_info_display.append(
                    "\n=== SLURM Queue Information ==="
                )
                self.job_info_display.append(
                    f"{'Partition':<15} {'Avail':<8} {'Nodes':<8} {'State':<12}"
                )
                self.job_info_display.append("-" * 43)
                for partition in partitions:
                    name = partition.get("name", "N/A")
                    avail = partition.get("availability", "N/A")
                    nodes = partition.get("nodes", "N/A")
                    state = partition.get("state", "N/A")
                    self.job_info_display.append(
                        f"{name:<15} {avail:<8} {nodes:<8} {state:<12}"
                    )
            else:
                self.job_info_display.append(
                    "No partition information available."
                )
        else:
            self.job_info_display.append(
                f"Failed to get queue info:\n{result.get('error', 'Unknown error')}"
            )

    def _clear_parameter_layout(self):
        """Clear all widgets from the module parameters layout."""
        while self.module_parameters_layout.count():
            item = self.module_parameters_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _create_parameter_widget(self, param_name, param_metadata):
        """Factory method to create appropriate widget based on parameter type.

        Parameters
        ----------
        param_name: Name of the parameter
        param_metadata: Metadata dict with 'type', 'default', 'min', 'max', etc.

        Returns
        -------
        tuple: (widget, original_type_string)
        """
        # Check for options first - if present, use combo box regardless of type
        if "options" in param_metadata:
            widget = QtWidgets.QComboBox()
            options = param_metadata["options"]
            widget.addItems([str(opt) for opt in options])
            default = param_metadata.get("default")
            if default is not None:
                index = widget.findText(str(default))
                if index >= 0:
                    widget.setCurrentIndex(index)
            return widget, "options"

        param_type = param_metadata.get("type", "str")

        if param_type == "int":
            widget = QtWidgets.QSpinBox()
            widget.setMinimum(param_metadata.get("min", -2147483648))
            widget.setMaximum(param_metadata.get("max", 2147483647))
            widget.setSingleStep(param_metadata.get("step", 1))
            default = param_metadata.get("default")
            if default is not None:
                widget.setValue(int(default))
            return widget, "int"

        elif param_type == "float":
            widget = QtWidgets.QDoubleSpinBox()
            widget.setMinimum(param_metadata.get("min", -1e308))
            widget.setMaximum(param_metadata.get("max", 1e308))
            widget.setSingleStep(param_metadata.get("step", 0.1))
            widget.setDecimals(6)
            default = param_metadata.get("default")
            if default is not None:
                widget.setValue(float(default))
            return widget, "float"

        elif param_type == "bool":
            widget = QtWidgets.QCheckBox()
            default = param_metadata.get("default", False)
            widget.setChecked(bool(default))
            return widget, "bool"

        elif param_type == "path":
            widget = DroppableLineEdit()
            default = param_metadata.get("default", "")
            if default is not None:
                widget.setText(str(default))
            if param_metadata.get("required", False):
                widget.setPlaceholderText(
                    "Required - drag file here or type path"
                )
            else:
                widget.setPlaceholderText("Drag file here or type path")
            return widget, "path"

        else:  # str or fallback
            widget = QtWidgets.QLineEdit()
            default = param_metadata.get("default", "")
            if default is not None:
                widget.setText(str(default))
            if param_metadata.get("required", False):
                widget.setPlaceholderText("Required")
            return widget, "str"

    def _parse_literal_string(self, text):
        """Try to parse a string representation of a Python literal back into its actual type.

        Handles tuples, lists, dicts, numbers, bools, None, etc.

        Parameters
        ----------
        text: String that might be a Python literal, e.g.,
              "('$$map', 'filepath')", "[1, 2, 3]", "{'key': 'value'}"

        Returns
        -------
        Parsed Python object if successful, original string otherwise
        """
        if not isinstance(text, str):
            return text

        stripped = text.strip()

        # Check if it looks like a Python literal
        # (starts with bracket/paren/brace or looks like a number/bool/None)
        if not stripped:
            return text

        first_char = stripped[0]
        # Check for likely Python literals
        if (
            first_char not in ("(", "[", "{", "-", "+")
            and not stripped[0].isdigit()
        ):
            # Could still be None, True, False
            if stripped not in ("None", "True", "False"):
                return text

        try:
            # Try to safely evaluate the string as a Python literal
            import ast

            result = ast.literal_eval(stripped)
            # Return the parsed result (tuple, list, dict, number, bool, None, etc.)
            return result
        except (ValueError, SyntaxError):
            # If parsing fails, return original string
            pass

        return text

    def _get_widget_value(self, widget, original_type, widget_info=None):
        """Get value from widget based on its original type.

        Parameters
        ----------
        widget: The Qt widget
        original_type: Original type string ('int', 'float', 'bool', 'str', 'path', 'options', 'dict')
        widget_info: ParameterWidgetInfo (needed for dict types)

        Returns
        -------
        str or dict or tuple: String representation of the value, dict for nested parameters,
                              or tuple for command references
        """
        # A parameter left in the "use default" state is omitted from the
        # workflow so the code default applies (top-level and nested alike).
        if widget_info is not None and getattr(
            widget_info, "use_default", False
        ):
            return None
        if (
            original_type == "dict"
            and widget_info
            and widget_info.sub_parameters
        ):
            # For dict types with nested parameters
            if isinstance(widget, QtWidgets.QCheckBox):
                # Optional dict: only include if checkbox is checked
                if not widget.isChecked():
                    return None

            # Recursively get values from sub-parameters
            nested_values = {}
            for (
                sub_param_name,
                sub_widget_info,
            ) in widget_info.sub_parameters.items():
                sub_value = self._get_widget_value(
                    sub_widget_info.widget,
                    sub_widget_info.original_type,
                    sub_widget_info,
                )
                if sub_value is not None:  # Only include non-None values
                    nested_values[sub_param_name] = sub_value
            return nested_values

        elif isinstance(widget, QtWidgets.QLineEdit):
            text = widget.text()
            # Try to parse as Python literal (tuple, list, dict, etc.)
            return self._parse_literal_string(text)
        elif isinstance(widget, QtWidgets.QComboBox):
            return widget.currentText()
        elif isinstance(widget, QtWidgets.QSpinBox):
            return widget.value()  # Return native int
        elif isinstance(widget, QtWidgets.QDoubleSpinBox):
            return widget.value()  # Return native float
        elif isinstance(widget, QtWidgets.QCheckBox):
            return widget.isChecked()  # Return native bool
        else:
            raise TypeError(f"Unknown widget type: {type(widget)}")

    def _set_widget_value(
        self, widget, value_data, original_type, widget_info=None
    ):
        """Set widget value from actionable format (native Python types).

        Parameters
        ----------
        widget: The Qt widget
        value_data: Value in actionable format (int, float, bool, str, tuple, list, dict, etc.)
        original_type: Original type string ('int', 'float', 'bool', 'str', 'path', 'options', 'dict')
        widget_info: ParameterWidgetInfo (needed for dict types)
        """
        if (
            original_type == "dict"
            and widget_info
            and widget_info.sub_parameters
        ):
            # For dict types with nested parameters
            if isinstance(value_data, dict):
                # value_data is a dict of nested values
                if isinstance(widget, QtWidgets.QCheckBox):
                    # Optional dict: check the checkbox to show nested params
                    widget.setChecked(True)

                    # Manually call the toggle function to ensure rows are shown
                    # (signal may not fire properly when loading)
                    if widget_info.toggle_function:
                        widget_info.toggle_function(2)  # 2 = Qt.Checked

                # Explicitly show nested rows using both methods as fallback
                # Method 1: Through sub_parameters
                for sub_widget_info in widget_info.sub_parameters.values():
                    if sub_widget_info.row_widget:
                        sub_widget_info.row_widget.setVisible(True)

                # Method 2: Through nested_rows attribute (if it exists)
                if hasattr(widget_info.row_widget, "nested_rows"):
                    for nested_row in widget_info.row_widget.nested_rows:
                        nested_row.setVisible(True)

                # Recursively set values in sub-parameters
                for (
                    sub_param_name,
                    sub_widget_info,
                ) in widget_info.sub_parameters.items():
                    if sub_param_name in value_data:
                        sub_value_data = value_data[sub_param_name]

                        # A nested value may itself be a command; it needs
                        # the same textbox conversion the top level gets
                        # in _populate_stored_parameters, or e.g. a
                        # spinbox would silently swallow it.
                        if self._is_command_value(sub_value_data):
                            self._convert_widget_to_textbox(
                                sub_param_name,
                                str(tuple(sub_value_data)),
                                sub_widget_info,
                            )
                            continue

                        # Recursively set nested parameter value
                        self._set_widget_value(
                            sub_widget_info.widget,
                            sub_value_data,
                            sub_widget_info.original_type,
                            sub_widget_info,
                        )
            # If value_data is None or not a dict, leave dict parameter unchecked/empty

        elif value_data is None:
            # "unset" (implicit None default of an optional parameter):
            # clear text inputs; number widgets keep their display and are
            # greyed/disabled by the default state
            if isinstance(widget, QtWidgets.QLineEdit):
                widget.setText("")
            elif isinstance(widget, QtWidgets.QCheckBox):
                widget.setChecked(False)

        elif isinstance(widget, QtWidgets.QLineEdit):
            widget.setText(str(value_data))
        elif isinstance(widget, QtWidgets.QComboBox):
            index = widget.findText(str(value_data))
            if index >= 0:
                widget.setCurrentIndex(index)
        elif isinstance(widget, QtWidgets.QSpinBox):
            try:
                widget.setValue(int(value_data))
            except (ValueError, TypeError):
                widget.setValue(widget.minimum())
        elif isinstance(widget, QtWidgets.QDoubleSpinBox):
            try:
                widget.setValue(float(value_data))
            except (ValueError, TypeError):
                widget.setValue(widget.minimum())
        elif isinstance(widget, QtWidgets.QCheckBox):
            # Handle native bools and string representations
            if isinstance(value_data, bool):
                widget.setChecked(value_data)
            else:
                # Handle string representations
                is_checked = str(value_data).lower() in (
                    "true",
                    "1",
                    "yes",
                    "on",
                )
                widget.setChecked(is_checked)

    @staticmethod
    def _is_command_value(value):
        """Return whether a stored parameter value is a `$` command tuple."""
        return (
            isinstance(value, (tuple, list))
            and len(value) >= 1
            and str(value[0]).startswith("$")
        )

    def _tile_param_binding(self, widget_info):
        """Return the tile parameter column a parameter is bound to.

        Parameters
        ----------
        widget_info: ParameterWidgetInfo of the row to inspect

        Returns
        -------
        str or None: Name of the registered tile parameter column the
            parameter maps to, or None if the parameter does not hold a
            per-channel mapping command.
        """
        if widget_info.original_type == "dict":
            return None

        try:
            value = self._get_widget_value(
                widget_info.widget,
                widget_info.original_type,
                widget_info,
            )
        except Exception:
            return None

        if not isinstance(value, (tuple, list)) or len(value) < 2:
            return None
        cmd = str(value[0])
        if not cmd.startswith("$"):
            return None
        # Only mapping commands bind to a per-tile column; $get_prior_result
        # and friends reference module results instead.
        if cmd.lstrip("$") not in ("map", "index"):
            return None

        name = value[1]
        # The builtin filepath/#tags columns are per-channel by definition
        # and shown in the dataset tree already - annotating them would be
        # noise on every loader module.
        if name not in self._tile_params():
            return None
        return name

    def _update_param_summary(self, widget_info):
        """Show the per-channel values a mapped parameter resolves to.

        Updates the summary label below a parameter row so that a mapping
        such as ``("$$map", "min_locs", 10)`` is not just an opaque tuple:
        the label spells out what each channel receives. Hides the label
        for parameters that are not bound to a tile parameter column.

        Parameters
        ----------
        widget_info: ParameterWidgetInfo of the row to update
        """
        label = widget_info.summary_label
        if label is None:
            return

        name = self._tile_param_binding(widget_info)
        channels = self.tree_data.get("channels", [])
        if name is None or not channels:
            label.setVisible(False)
            label.clear()
            label.setToolTip("")
            return

        entry = self._tile_params()[name]
        scope = entry.get("scope", "channel")
        default = entry.get("default")
        datasets = self.tree_data.get("datasets", [])

        if scope == "cell":
            values = entry.get("values", {})
            n_set = sum(
                1
                for ds in datasets
                for ch in channels
                if ch in values.get(ds, {})
            )
            n_total = len(datasets) * len(channels)
            text = (
                f"⇄ per-cell ({name}): {n_set} of {n_total} cells "
                f"set  (default {default!r})"
            )
            detail = [
                f"{ds}/{ch} = {self.resolve_tile_param(name, ds, ch)!r}"
                for ds in datasets
                for ch in channels
            ]
        else:
            pairs = [
                f"{ch} = {self.resolve_tile_param(name, None, ch)!r}"
                for ch in channels
            ]
            shown = pairs[:_SUMMARY_MAX_CHANNELS]
            if len(pairs) > _SUMMARY_MAX_CHANNELS:
                n_more = len(pairs) - _SUMMARY_MAX_CHANNELS
                shown.append(f"… (+{n_more} more)")
            text = (
                "⇄ per-channel: "
                + ", ".join(shown)
                + f"  (default {default!r})"
            )
            detail = pairs

        label.setText(text)
        # The visible text may be elided; the tooltip always lists every
        # channel.
        label.setToolTip(
            f"Tile parameter column '{name}' (scope: {scope})\n"
            + "\n".join(detail)
            + f"\ndefault: {default!r}"
        )
        label.setVisible(True)

    def _refresh_param_summaries(self):
        """Update the per-channel summary of every visible parameter row."""
        widgets = getattr(self, "parameter_widgets", None)
        if not widgets:
            return
        for widget_info in widgets.values():
            self._update_param_summary(widget_info)
            for sub_info in widget_info.sub_parameters.values():
                self._update_param_summary(sub_info)

    def _on_cmd_button_clicked(self, param_name, widget_info=None):
        """Handle cmd button click - opens prior result dialog.

        Parameters
        ----------
        param_name: Name of the parameter to populate
        widget_info: ParameterWidgetInfo of the row whose button was
            clicked. Required for nested sub-parameters, which are not
            registered in self.parameter_widgets; defaults to the
            top-level row of that name.
        """
        # Determine which workflow list to use
        current_tab_index = self.workflow_tabs.currentIndex()
        if current_tab_index == 0:
            workflow_modules = self.single_workflow_modules
            curr_module_index = self._selected_module_index(
                self.single_workflow_list
            )
        elif current_tab_index == 1:
            workflow_modules = self.aggregation_workflow_modules
            curr_module_index = self._selected_module_index(
                self.aggregation_workflow_list
            )
        else:
            return

        # "Previous Module Result" resolves relative to where this module sits
        # in the workflow. When editing an existing module, that is its own
        # index. When composing a NEW module (not yet added), it will be
        # inserted right after the current selection - or appended when nothing
        # is selected - so point the dialog at that prospective slot (mirroring
        # add_module's insert math); otherwise it would offer the results of
        # the module two positions back.
        if self._editing_existing_module():
            prev_ref_index = curr_module_index
        elif curr_module_index >= 0:
            prev_ref_index = curr_module_index + 1
        else:
            prev_ref_index = len(workflow_modules)

        # Read the parameter's current value so the dialog can open on an
        # existing command (e.g. to review/edit a per-channel mapping).
        current_value = None
        if widget_info is None:
            widget_info = self.parameter_widgets.get(param_name)
        if widget_info is not None:
            try:
                current_value = self._get_widget_value(
                    widget_info.widget,
                    widget_info.original_type,
                    widget_info,
                )
            except Exception:
                current_value = None

        # Create dialog
        dialog = ParameterCmdDialog(
            workflow_modules,
            self.module_descriptor,
            prev_ref_index,
            self,
            param_name=param_name,
            current_value=current_value,
        )
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            command_str = dialog.command_result.text()
            # Convert widget to QLineEdit and populate
            self._convert_widget_to_textbox(
                param_name, command_str, widget_info
            )
        # Per-channel values are edited inline in the dialog and written
        # through immediately, so refresh even when the dialog was
        # cancelled.
        self._refresh_param_summaries()

    # def _handle_prior_result_command(self, param_name):
    #     """Open dialog for selecting prior result reference.

    #     Args:
    #         param_name: Name of the parameter to populate
    #     """

    #     if not workflow_modules:
    #         QtWidgets.QMessageBox.warning(
    #             self,
    #             "No Prior Modules",
    #             "There are no prior modules in the workflow to reference."
    #         )
    #         # Reset command combo
    #         widget_info = self.parameter_widgets[param_name]
    #         widget_info.command_combo.setCurrentIndex(0)
    #         return

    def _convert_widget_to_textbox(
        self, param_name, initial_value="", widget_info=None
    ):
        """Convert parameter widget to QLineEdit for command values.

        Parameters
        ----------
        param_name: Name of the parameter
        initial_value: Initial text to populate
        widget_info: ParameterWidgetInfo of the row to convert. Required
            for nested sub-parameters, which are not registered in
            self.parameter_widgets; defaults to the top-level row of that
            name.
        """
        if widget_info is None:
            widget_info = self.parameter_widgets[param_name]
        row_widget = widget_info.row_widget
        # The row's own layout is the outer vertical box; the label/widget/
        # cmd row we need to splice into is field_layout.
        row_layout = getattr(row_widget, "field_layout", row_widget.layout())

        # Remove old widget (at index 1, between label and command combo)
        old_widget = widget_info.widget
        row_layout.removeWidget(old_widget)
        old_widget.deleteLater()

        # Create new QLineEdit
        new_widget = QtWidgets.QLineEdit()
        new_widget.setText(initial_value)
        new_widget.setToolTip(widget_info.metadata.get("description", ""))
        new_widget.editingFinished.connect(self._on_parameter_changed)

        # Insert at position 1 (after label, before command combo)
        row_layout.insertWidget(1, new_widget, stretch=2)

        # Update stored reference
        widget_info.widget = new_widget

        # A command value is an explicit override, never the code default:
        # clear the default state so the value is collected (and the label
        # un-greys).
        self._apply_param_default_state(widget_info, False, persist=False)

        # The new value may be a per-channel mapping - reflect it below
        # the row.
        self._update_param_summary(widget_info)

        # Trigger validation update
        self._on_parameter_changed()

    def _create_parameter_row(
        self, param_name, param_metadata, indent_level=0, module_name=None
    ):
        """Create a parameter row with widgets, supporting nested dicts.

        Parameters
        ----------
        param_name: Name of the parameter
        param_metadata: Metadata dict with type, description, default, etc.
        indent_level: Indentation level for nested parameters (0 = top level)
        module_name: Name of the owning module, used to look up a
            changed-parameter marker in ``PARAM_CHANGE_FLAGS``. Passed through
            to recursive nested-param calls so sub-params carry their parent
            module's name (optional).

        Returns
        -------
        ParameterWidgetInfo: Widget info for this parameter
        """
        # Create row container. The field row (label/widget/cmd) sits in a
        # horizontal layout; below it hangs a summary label that describes
        # per-channel values when the parameter is mapped to a tile
        # parameter column. Keeping both inside row_widget means nested
        # rows and the optional-dict visibility toggle keep working
        # unchanged.
        row_widget = QtWidgets.QWidget()
        outer_layout = QtWidgets.QVBoxLayout(row_widget)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        row_layout = QtWidgets.QHBoxLayout()
        row_layout.setContentsMargins(indent_level * 20, 2, 0, 2)
        outer_layout.addLayout(row_layout)

        summary_label = QtWidgets.QLabel()
        summary_label.setWordWrap(True)
        summary_label.setStyleSheet("color: gray; font-style: italic;")
        summary_label.setContentsMargins(indent_level * 20 + 12, 0, 0, 2)
        summary_label.setVisible(False)
        outer_layout.addWidget(summary_label)

        # _convert_widget_to_textbox swaps the input widget in place and
        # needs the field row, not the outer layout.
        row_widget.field_layout = row_layout

        # Create label; a spec-declared unit becomes part of it,
        # e.g. "radius [nm]"
        unit = param_metadata.get("unit")
        display_name = f"{param_name} [{unit}]" if unit else param_name
        label = QtWidgets.QLabel(display_name)
        if param_metadata.get("required", False):
            font = label.font()
            font.setBold(True)
            label.setFont(font)
        row_layout.addWidget(label, stretch=0)

        # Check if this is a dict with nested properties
        param_type = param_metadata.get("type", "str")
        properties = param_metadata.get("properties", {})

        if param_type == "dict" and properties:
            # Handle nested dict parameter
            is_required = param_metadata.get("required", False)
            sub_parameters = {}
            sub_rows = []

            if is_required:
                # # Required dict: show label, create nested rows immediately
                # placeholder_widget = QtWidgets.QLabel("(nested parameters below)")
                # placeholder_widget.setStyleSheet("color: gray; font-style: italic;")
                # row_layout.addWidget(placeholder_widget, stretch=2)
                checkbox = QtWidgets.QCheckBox("Enable")
                checkbox.setChecked(True)
                row_layout.addWidget(checkbox, stretch=2)

                # Create cmd button (disabled for dict types)
                cmd_button = QtWidgets.QPushButton("cmd")
                cmd_button.setFixedWidth(50)
                cmd_button.setEnabled(False)  # Disable for dict types
                cmd_button.setToolTip("Create command to assign this value.")
                row_layout.addWidget(cmd_button, stretch=0)

                # Create nested parameter rows
                for sub_param_name, sub_param_metadata in properties.items():
                    sub_widget_info = self._create_parameter_row(
                        sub_param_name,
                        sub_param_metadata,
                        indent_level + 1,
                        module_name=module_name,
                    )
                    sub_parameters[sub_param_name] = sub_widget_info
                    sub_rows.append(sub_widget_info.row_widget)

                # Connect checkbox to trigger auto-save
                checkbox.stateChanged.connect(self._on_parameter_changed)

            else:
                # Optional dict: show checkbox, create nested rows (initially hidden)
                checkbox = QtWidgets.QCheckBox("Enable")
                checkbox.setChecked(False)
                row_layout.addWidget(checkbox, stretch=2)

                # Create cmd button (disabled for dict types)
                cmd_button = QtWidgets.QPushButton("cmd")
                cmd_button.setFixedWidth(50)
                cmd_button.setEnabled(False)
                row_layout.addWidget(cmd_button, stretch=0)

                # Create nested parameter rows (initially hidden)
                for sub_param_name, sub_param_metadata in properties.items():
                    sub_widget_info = self._create_parameter_row(
                        sub_param_name,
                        sub_param_metadata,
                        indent_level + 1,
                        module_name=module_name,
                    )
                    sub_parameters[sub_param_name] = sub_widget_info
                    sub_rows.append(sub_widget_info.row_widget)
                    sub_widget_info.row_widget.setVisible(
                        False
                    )  # Hide initially

                # Connect checkbox to toggle visibility
                def toggle_nested_params(state):
                    # stateChanged passes int (0=unchecked, 2=checked), convert to bool
                    is_checked = bool(state)
                    for sub_row in sub_rows:
                        sub_row.setVisible(is_checked)
                    # Also trigger parameter update for auto-save
                    self._on_parameter_changed()

                checkbox.stateChanged.connect(toggle_nested_params)

            # Store nested rows in row_widget for later access
            row_widget.nested_rows = sub_rows

            widget_info = ParameterWidgetInfo(
                widget=checkbox,
                cmd_button=cmd_button,
                row_widget=row_widget,
                metadata=param_metadata,
                original_type="dict",
                sub_parameters=sub_parameters,
                toggle_function=(
                    toggle_nested_params if not is_required else None
                ),
                summary_label=summary_label,
            )
            return widget_info

        else:
            # Regular parameter (not a dict)
            widget, original_type = self._create_parameter_widget(
                param_name, param_metadata
            )

            # Set tooltip
            description = param_metadata.get("description", "")
            description = textwrap.fill(description)
            if description:
                widget.setToolTip(description)
                label.setToolTip(description)

            # Connect type-specific validation signal
            if isinstance(widget, QtWidgets.QLineEdit):
                widget.editingFinished.connect(self._on_parameter_changed)
            elif isinstance(widget, QtWidgets.QComboBox):
                widget.currentTextChanged.connect(self._on_parameter_changed)
            elif isinstance(
                widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)
            ):
                widget.valueChanged.connect(self._on_parameter_changed)
            elif isinstance(widget, QtWidgets.QCheckBox):
                widget.stateChanged.connect(self._on_parameter_changed)

            row_layout.addWidget(widget, stretch=2)

            # A parameter whose behaviour/units changed in a recent release
            # gets an amber "changed" marker (distinct from the main label,
            # which _apply_param_default_state restyles). It auto-expires a few
            # releases after ``changed_in`` via _param_flag_active.
            change_marker = None
            flag = PARAM_CHANGE_FLAGS.get((module_name, param_name))
            if flag and _param_flag_active(flag["changed_in"]):
                change_marker = QtWidgets.QLabel("⚠ changed")
                change_marker.setStyleSheet(
                    "color: #B8860B; font-weight: bold;"
                )
                change_marker.setToolTip(
                    flag["message"] + f"  (changed in v{flag['changed_in']})"
                )
                row_layout.addWidget(change_marker, stretch=0)

            # Create cmd button
            cmd_button = QtWidgets.QPushButton("cmd")
            cmd_button.setFixedWidth(50)
            row_layout.addWidget(cmd_button, stretch=0)

            # Per-branch toggle: hidden unless a branch sub-module is being
            # edited. Checking it makes this parameter branch-specific,
            # i.e. ("$branch", [v0, v1, ...]).
            per_branch_checkbox = QtWidgets.QCheckBox("per-branch")
            per_branch_checkbox.setToolTip(
                "Give this parameter a different value for each branch"
            )
            per_branch_checkbox.setVisible(False)
            row_layout.addWidget(per_branch_checkbox, stretch=0)

            # A top-level optional parameter gets a clickable label toggling
            # default<->override (see _apply_param_default_state). This
            # includes optional parameters WITHOUT a spec default: their
            # implicit default is None ("unset" - omitted from the workflow
            # so the module's own fallback applies), which number widgets
            # could not express otherwise. Excluded from the toggle:
            # command-tuple defaults (e.g. ("$$map", "filepath")) are
            # recommended arguments rather than code defaults - they
            # pre-fill in override state and are written to the workflow;
            # optional dict parameters keep their own enable-checkbox;
            # nested dict sub-parameters, because a module reads its dict
            # sub-schema as a whole (e.g. load_dataset_movie's
            # sample_movie["filename"]), so omitting a defaulted sub-key
            # would leave an incomplete dict and crash.
            _default = param_metadata.get("default")
            has_default = (
                indent_level == 0
                and not param_metadata.get("required", False)
                and not self._is_command_value(_default)
                and (_default is not None or original_type != "dict")
            )
            widget_info = ParameterWidgetInfo(
                widget=widget,
                cmd_button=cmd_button,
                row_widget=row_widget,
                metadata=param_metadata,
                original_type=original_type,
                summary_label=summary_label,
                per_branch_checkbox=per_branch_checkbox,
                label=label,
                param_name=param_name,
                has_default=has_default,
                default_value=param_metadata.get("default"),
                display_name=display_name,
                change_marker=change_marker,
            )

            # Capture the widget info itself, not just the name: nested
            # sub-parameters are not registered in self.parameter_widgets
            # (only top-level names are), so a name lookup would miss them.
            cmd_button.clicked.connect(
                lambda checked, pn=param_name, wi=widget_info: (
                    self._on_cmd_button_clicked(pn, wi)
                )
            )
            per_branch_checkbox.toggled.connect(
                lambda checked, pn=param_name: (
                    self._on_per_branch_toggled(pn, checked)
                )
            )
            if has_default:
                label.setCursor(
                    QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor)
                )

                def _toggle_default(event, wi=widget_info):
                    self._apply_param_default_state(
                        wi, not wi.use_default, persist=True
                    )

                label.mousePressEvent = _toggle_default
                # start greyed/disabled, using the code default (no save yet;
                # the form is still being built)
                self._apply_param_default_state(
                    widget_info, True, persist=False
                )
            return widget_info

    def _populate_parameter_widgets(self, module_params, module_name=None):
        """Create and populate parameter entry widgets from module parameters.

        Parameters
        ----------
        module_params: Dict of parameter definitions with keys as parameter names
                       and values as dicts containing 'type', 'description', 'default',
                       'required', etc.
        module_name: Name of the module being rendered, threaded through to
                     each row so changed-parameter markers can be looked up in
                     ``PARAM_CHANGE_FLAGS`` (optional).
        """
        if not module_params:
            # Show "No parameters" message if module has no parameters
            no_params_label = QtWidgets.QLabel("No parameters")
            no_params_label.setStyleSheet("color: gray; font-style: italic;")
            self.module_parameters_layout.addWidget(no_params_label)
            self.module_parameters_layout.addStretch()
            return

        for param_name, param_metadata in module_params.items():
            # Create parameter row (handles nested dicts recursively)
            widget_info = self._create_parameter_row(
                param_name,
                param_metadata,
                indent_level=0,
                module_name=module_name,
            )
            self.parameter_widgets[param_name] = widget_info

            # Add main row to layout
            self.module_parameters_layout.addWidget(widget_info.row_widget)

            # Add nested rows if this is a dict parameter
            if hasattr(widget_info.row_widget, "nested_rows"):
                for sub_row in widget_info.row_widget.nested_rows:
                    self.module_parameters_layout.addWidget(sub_row)

        # Add stretch at the end to push widgets to the top
        self.module_parameters_layout.addStretch()

        self._wire_conditional_visibility(module_params)
        self._refresh_param_summaries()

    def _current_widget_text(self, widget):
        """Return a widget's current value as a string (for ``visible_if``)."""
        if isinstance(widget, QtWidgets.QComboBox):
            return widget.currentText()
        if isinstance(widget, QtWidgets.QCheckBox):
            return str(widget.isChecked())
        if isinstance(widget, QtWidgets.QLineEdit):
            return widget.text()
        if isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
            return str(widget.value())
        return ""

    def _wire_conditional_visibility(self, module_params):
        """Show a parameter row only while a controlling parameter matches.

        A spec may declare ``"visible_if": {control_param: [values]}``; the
        row is shown only while ``control_param``'s widget currently holds one
        of ``values`` (e.g. reveal ``spline_calibration`` only for the spline
        fitting methods). The controlling widget's change signal keeps it live.

        Parameters
        ----------
        module_params : dict
            The module's parameter spec (name -> metadata).
        """
        for param_name, param_metadata in module_params.items():
            visible_if = param_metadata.get("visible_if")
            if not visible_if:
                continue
            dep_info = self.parameter_widgets.get(param_name)
            if dep_info is None:
                continue
            for control_name, allowed in visible_if.items():
                ctrl_info = self.parameter_widgets.get(control_name)
                if ctrl_info is None:
                    continue
                ctrl_widget = ctrl_info.widget
                allowed_set = {str(v) for v in allowed}

                def _apply(
                    _=None, dep=dep_info, cw=ctrl_widget, allowed=allowed_set
                ):
                    dep.row_widget.setVisible(
                        self._current_widget_text(cw) in allowed
                    )

                if isinstance(ctrl_widget, QtWidgets.QComboBox):
                    ctrl_widget.currentTextChanged.connect(_apply)
                elif isinstance(ctrl_widget, QtWidgets.QCheckBox):
                    ctrl_widget.stateChanged.connect(_apply)
                _apply()

    def _validate_parameters(self):
        """Validate that all required parameters are filled.

        Returns
        -------
        bool: True if all required parameters have values, False otherwise
        """
        all_valid = True
        for param_name, widget_info in self.parameter_widgets.items():
            is_required = widget_info.metadata.get("required", False)
            widget = widget_info.widget

            # Check if empty based on widget type
            is_empty = False
            if isinstance(widget, QtWidgets.QLineEdit):
                is_empty = not widget.text().strip()
            elif isinstance(widget, QtWidgets.QComboBox):
                # Combo boxes always have a selection, never considered "empty"
                is_empty = False
            elif isinstance(
                widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)
            ):
                # Spinboxes always have a value, never considered "empty"
                is_empty = False
            elif isinstance(widget, QtWidgets.QCheckBox):
                # Checkboxes always have a state, never considered "empty"
                is_empty = False

            if is_required and is_empty:
                # Visual feedback: red border for empty required fields (only QLineEdit)
                widget.setStyleSheet("border: 1px solid red;")
                all_valid = False
            else:
                # Clear styling if valid
                widget.setStyleSheet("")

        # Enable/disable "Add module" button based on validation
        self.add_module_button.setEnabled(all_valid)
        return all_valid

    def _update_editing_workflow_item(self):
        """Update parameters in workflow list if currently editing an existing item."""
        # Only update if we're editing an existing workflow item
        if self.editing_workflow_index < 0 or self.editing_workflow_tab < 0:
            return

        # Capture current parameter values from widgets
        param_values = {}
        for param_name, widget_info in self.parameter_widgets.items():
            value = self._get_widget_value(
                widget_info.widget, widget_info.original_type, widget_info
            )
            # Skip None values (from unchecked optional dicts)
            if value is not None:
                param_values[param_name] = value

        # Resolve the workflow list for the editing tab.
        if self.editing_workflow_tab == 0:  # Single Dataset Workflow
            modules = self.single_workflow_modules
            tabname = "single"
        elif self.editing_workflow_tab == 1:  # Aggregation Workflow
            modules = self.aggregation_workflow_modules
            tabname = "aggregation"
        else:
            return

        idx = self.editing_workflow_index
        if not (0 <= idx < len(modules)):
            return

        # When editing a branch sub-module, write back into the branch's
        # branch_modules / join_modules list (in place).
        subnode = self.editing_workflow_subnode
        if subnode is not None:
            branch_params = modules[idx][1]
            if not isinstance(branch_params, dict):
                return
            key = (
                "branch_modules"
                if subnode["section"] == "branch"
                else "join_modules"
            )
            submods = branch_params.get(key)
            j = subnode["sub"]
            if not (isinstance(submods, list) and 0 <= j < len(submods)):
                return
            sub = submods[j]
            if not (isinstance(sub, (tuple, list)) and sub):
                return
            sub_name = sub[0]
            old_sub_params = (
                sub[1] if len(sub) > 1 and isinstance(sub[1], dict) else {}
            )
            # Re-wrap per-branch overrides: an edited scalar is written into
            # this branch id's slot of ("$branch", [...]), leaving the other
            # branches' values intact.
            if self._branch_override_params and self.editing_branch_context:
                bid = self.editing_branch_context["branch_id"]
                for pname, per_branch in self._branch_override_params.items():
                    if pname in param_values:
                        new_list = list(per_branch)
                        if bid < len(new_list):
                            new_list[bid] = param_values[pname]
                        else:
                            new_list.append(param_values[pname])
                        param_values[pname] = ("$branch", new_list)
                        # keep the in-memory list current for further edits
                        self._branch_override_params[pname] = new_list
            if old_sub_params != param_values:
                submods[j] = (sub_name, param_values)
                self._log_workflow_config_event(
                    "modules.branch_sub_params_changed",
                    tab=tabname,
                    index=idx,
                    section=subnode["section"],
                    sub=j,
                    module=sub_name,
                    params=param_values,
                )
            return

        # Top-level module (keep the module name, update parameters).
        module_name, old_params = modules[idx]
        # A branch module's branch_modules / join_modules are managed by the
        # inline workflow-list editor, not the parameter form. Never let the
        # form's text round-trip clobber them: preserve the stored values.
        if module_name == "branch" and isinstance(old_params, dict):
            for nested_key in ("branch_modules", "join_modules"):
                if nested_key in old_params:
                    param_values[nested_key] = old_params[nested_key]
                else:
                    param_values.pop(nested_key, None)
        # Reserved "#"-prefixed directives (e.g. #run_on_channels) are managed
        # by their own controls, not the parameter form; carry them through so
        # the widget-only capture above does not drop them.
        if isinstance(old_params, dict):
            for rkey, rval in old_params.items():
                if isinstance(rkey, str) and rkey.startswith("#"):
                    param_values[rkey] = rval
        if old_params != param_values:
            modules[idx] = (module_name, param_values)
            self._log_workflow_config_event(
                "modules.params_changed",
                tab=tabname,
                index=idx,
                module=module_name,
                params=param_values,
            )

    def _on_parameter_changed(self):
        """Called when a parameter textbox loses focus (editingFinished signal)."""
        self._validate_parameters()
        # Auto-add on the FIRST parameter change while composing a new module,
        # so a forgotten "Add module" click does not lose the edit. Guards: not
        # during programmatic population; not already editing an existing item;
        # a real module is selected; and the form is valid (required params
        # filled, so add_module won't insert an invalid module). add_module
        # switches to editing the just-added module, so a second parameter
        # change falls through to the auto-save below instead of adding again.
        if (
            not self._loading_parameters
            and not self._editing_existing_module()
            and self.module_combobox.currentText() != "Select module"
            and self.add_module_button.isEnabled()
        ):
            self.add_module()
            self._update_module_button_mode()
            return
        # Auto-save parameters if editing an existing workflow item
        self._update_editing_workflow_item()

    def on_module_changed(self, text):
        """Update the module description when a new module is selected."""
        # The combo is editable (searchable): while the user types a substring
        # to filter, currentTextChanged fires per keystroke with partial text
        # that is not a real module. Act only on the placeholder or a genuine
        # palette item (picked from the completer); ignore partial text.
        if text != "Select module" and self.module_combobox.findText(text) < 0:
            return
        # Clear editing state when user manually changes module
        # (This is only called via signal when not blocked, i.e., manual user action)
        if not self.module_combobox.signalsBlocked():
            self.editing_workflow_index = -1
            self.editing_workflow_tab = -1
            self.editing_workflow_subnode = None
            self._clear_branch_context()
            # Manual pick means "compose a new module" -> Add mode.
            self._update_module_button_mode()

        if text == "Select module":
            self.current_module_desc.setText("No module selected")
            self.add_module_button.setEnabled(False)
        else:
            try:
                desc = self.module_descriptor.get_docstring(text)

                # Use inspect.cleandoc to properly handle docstrings with unindented first line
                desc = inspect.cleandoc(desc)

                # Extract only the summary part before Args/Returns/etc sections
                section_headers = [
                    "Args:",
                    "Arguments:",
                    "Parameters:",
                    "Params:",
                    "Returns:",
                    "Return:",
                    "Yields:",
                    "Yield:",
                    "Raises:",
                    "Raise:",
                    "Note:",
                    "Notes:",
                    "Example:",
                    "Examples:",
                    "See Also:",
                    "Attributes:",
                    "References:",
                    "Warnings:",
                    "Warning:",
                ]

                # Find the first occurrence of any section header
                min_index = len(desc)
                for header in section_headers:
                    index = desc.find(header)
                    if index != -1 and index < min_index:
                        min_index = index

                # Crop to summary only
                if min_index < len(desc):
                    desc = desc[:min_index].strip()

                # Join lines unless they end with a full stop
                lines = desc.split("\n")
                processed_lines = []
                current_para = []

                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    current_para.append(line)
                    if line.endswith("."):
                        processed_lines.append(" ".join(current_para))
                        current_para = []

                # Add any remaining paragraph
                if current_para:
                    processed_lines.append(" ".join(current_para))

                # Render the summary as rich text: one paragraph per
                # sentence-group so the label word-wraps to the available
                # width on its own (no manual character-width guessing) and
                # gives readable spacing between paragraphs.
                import html as _html

                paragraphs = "".join(
                    "<p style='margin:0 0 8px 0;'>{}</p>".format(
                        _html.escape(para)
                    )
                    for para in processed_lines
                )
                if not paragraphs:
                    paragraphs = "<p style='margin:0;'>No description "
                    paragraphs += "available.</p>"
                self.current_module_desc.setText(paragraphs)
            except Exception as e:
                raise e
                self.current_module_desc.setText(
                    f"There was an error loading the description of the module {text}."
                )

            # Set up parameter entry widgets
            desc_fun = getattr(self.module_descriptor, text)
            module_params, _ = desc_fun()

            # The branch module's sub-workflows (branch_modules / join_modules)
            # are built as indented rows in the workflow list, not typed as raw
            # argument text; hide them from the parameter form. The runner
            # injects parameter_command_executor, so it is never user-set.
            if text == "branch":
                module_params = {
                    k: v
                    for k, v in module_params.items()
                    if k
                    not in (
                        "branch_modules",
                        "join_modules",
                        "parameter_command_executor",
                    )
                }

            # Clear existing parameter widgets
            self._clear_parameter_layout()
            self.parameter_widgets.clear()

            # Populate new parameter widgets (guarded so the programmatic
            # value-setting does not trip the compose-time auto-add).
            self._loading_parameters = True
            try:
                self._populate_parameter_widgets(
                    module_params, module_name=text
                )
            finally:
                self._loading_parameters = False

            # branch: sub-workflows are edited inline as indented rows.
            if text == "branch":
                self._add_branch_inline_hint()

            # pick_origami: offer an interactive phase-space preview to set
            # the localizations-per-frame window from the geometry + kinetics.
            if text == "pick_origami":
                self._add_phasespace_preview_button()

            # Validate parameters and update button state
            self._validate_parameters()

    def _add_phasespace_preview_button(self):
        """Add the pick_origami 'Preview phase space' button below its params."""
        btn = QtWidgets.QPushButton("Preview phase space …")
        btn.setToolTip(
            "Simulate the expected origami nlocs/rmsd phase space from the "
            "geometry + kinetics and set the localizations-per-frame window."
        )
        btn.clicked.connect(self._open_phasespace_preview)
        self.module_parameters_layout.addWidget(btn)

    def _add_branch_inline_hint(self):
        """Note that branch/join sub-modules are edited as indented rows."""
        hint = QtWidgets.QLabel(
            "Branch and join sub-modules are edited as indented rows in the "
            "workflow list below: select a '+ add ... module' row and pick a "
            "module to add it, just like a top-level module."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray; font-style: italic;")
        self.module_parameters_layout.addWidget(hint)

    def _current_module_parameter_values(self):
        """Collect the current parameter values from the entry widgets."""
        param_values = {}
        for name, widget_info in self.parameter_widgets.items():
            try:
                value = self._get_widget_value(
                    widget_info.widget,
                    widget_info.original_type,
                    widget_info,
                )
            except Exception:
                value = None
            if value is not None:
                param_values[name] = value
        return param_values

    def _open_phasespace_preview(self):
        """Open the origami phase-space preview dialog."""
        dialog = PhaseSpacePreviewDialog(
            self,
            self._current_module_parameter_values(),
            self._apply_phasespace_window,
        )
        dialog.exec()

    def _apply_phasespace_window(
        self, min_n_locs_per_frame, max_n_locs_per_frame, min_rmsd, max_rmsd
    ):
        """Write the previewed pick window into the parameter widgets."""
        updates = (
            ("min_n_locs_per_frame", min_n_locs_per_frame),
            ("max_n_locs_per_frame", max_n_locs_per_frame),
            ("min_rmsd", min_rmsd),
            ("max_rmsd", max_rmsd),
        )
        for name, value in updates:
            widget_info = self.parameter_widgets.get(name)
            if widget_info is None:
                continue
            widget = widget_info.widget
            if isinstance(widget, QtWidgets.QLineEdit):
                widget.setText(f"{value:.6g}")
            elif isinstance(widget, QtWidgets.QDoubleSpinBox):
                widget.setValue(float(value))
            elif isinstance(widget, QtWidgets.QSpinBox):
                widget.setValue(int(round(value)))


def _app_icon():
    """Return a QIcon for the application, or an empty QIcon on failure."""
    try:
        import importlib.resources
        import pathlib

        # Strategy 1: importlib.resources (wheel installs)
        try:
            p = importlib.resources.files("picasso_workflow").joinpath(
                "picasso-workflow.ico"
            )
            ico = pathlib.Path(str(p)).resolve()
            if ico.exists():
                return QtGui.QIcon(str(ico))
        except Exception:
            pass

        # Strategy 2: relative to this file (editable installs)
        ico = pathlib.Path(__file__).parent / "picasso-workflow.ico"
        if ico.exists():
            return QtGui.QIcon(str(ico))
    except Exception:
        pass
    return QtGui.QIcon()


def main():
    # Windows groups taskbar buttons by -- and shows the icon of -- the
    # process's "AppUserModelID". Launched via the shortcut's wscript/pythonw
    # host, the app otherwise inherits the host's generic icon on the taskbar
    # even though setWindowIcon is set. Pin an explicit id BEFORE the first
    # window is created so our own icon drives the taskbar button too. The id
    # matches the macOS .app CFBundleIdentifier for consistency.
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "org.jungmannlab.picasso-workflow"
            )
        except Exception:
            pass
    app = QtWidgets.QApplication(sys.argv)
    app.setWindowIcon(_app_icon())

    # Keep a reference so the excepthook closure can use it even before
    # Window() returns.  It is None only if construction itself raises.
    window = None

    def excepthook(exc_type, exc_value, exc_tb):
        message = "".join(
            traceback.format_exception(exc_type, exc_value, exc_tb)
        )
        try:
            lib.cancel_dialogs()
            QtCore.QCoreApplication.instance().processEvents()
        except Exception:
            pass
        # QMessageBox.critical already shows the dialog and returns the
        # clicked button (an int) — do not call .exec_() on the return value.
        QtWidgets.QMessageBox.critical(window, "An error occurred", message)
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    # Install before creating Window so construction errors are caught.
    sys.excepthook = excepthook

    try:
        window = Window()
    except Exception:
        message = traceback.format_exc()
        QtWidgets.QMessageBox.critical(None, "Startup error", message)
        sys.exit(1)

    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
