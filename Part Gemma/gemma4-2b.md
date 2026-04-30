
A module that was compiled using NumPy 1.x cannot be run in
NumPy 2.4.4 as it may crash. To support both 1.x and 2.x
versions of NumPy, modules must be compiled with NumPy 2.0.
Some module may need to rebuild instead e.g. with 'pybind11>=2.12'.

If you are a user of the module, the easiest solution will be to
downgrade to 'numpy<2' or try to upgrade the affected module.
We expect that some modules will need time to support NumPy 2.

Traceback (most recent call last):  File "/home/Zacha/capstone/AI-Capstone-2026/Part Gemma/inference.py", line 64, in <module>
    import tensorflow as tf
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/__init__.py", line 47, in <module>
    from tensorflow._api.v2 import __internal__
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/_api/v2/__internal__/__init__.py", line 8, in <module>
    from tensorflow._api.v2.__internal__ import autograph
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/_api/v2/__internal__/autograph/__init__.py", line 8, in <module>
    from tensorflow.python.autograph.core.ag_ctx import control_status_ctx # line: 34
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/autograph/core/ag_ctx.py", line 21, in <module>
    from tensorflow.python.autograph.utils import ag_logging
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/autograph/utils/__init__.py", line 17, in <module>
    from tensorflow.python.autograph.utils.context_managers import control_dependency_on_returns
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/autograph/utils/context_managers.py", line 19, in <module>
    from tensorflow.python.framework import ops
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/framework/ops.py", line 46, in <module>
    from tensorflow.python import pywrap_tfe
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/pywrap_tfe.py", line 25, in <module>
    from tensorflow.python._pywrap_tfe import *
AttributeError: _ARRAY_API not found
AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'

A module that was compiled using NumPy 1.x cannot be run in
NumPy 2.4.4 as it may crash. To support both 1.x and 2.x
versions of NumPy, modules must be compiled with NumPy 2.0.
Some module may need to rebuild instead e.g. with 'pybind11>=2.12'.

If you are a user of the module, the easiest solution will be to
downgrade to 'numpy<2' or try to upgrade the affected module.
We expect that some modules will need time to support NumPy 2.

Traceback (most recent call last):  File "/home/Zacha/capstone/AI-Capstone-2026/Part Gemma/inference.py", line 64, in <module>
    import tensorflow as tf
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/__init__.py", line 47, in <module>
    from tensorflow._api.v2 import __internal__
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/_api/v2/__internal__/__init__.py", line 8, in <module>
    from tensorflow._api.v2.__internal__ import autograph
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/_api/v2/__internal__/autograph/__init__.py", line 8, in <module>
    from tensorflow.python.autograph.core.ag_ctx import control_status_ctx # line: 34
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/autograph/core/ag_ctx.py", line 21, in <module>
    from tensorflow.python.autograph.utils import ag_logging
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/autograph/utils/__init__.py", line 17, in <module>
    from tensorflow.python.autograph.utils.context_managers import control_dependency_on_returns
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/autograph/utils/context_managers.py", line 19, in <module>
    from tensorflow.python.framework import ops
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/framework/ops.py", line 49, in <module>
    from tensorflow.python.client import pywrap_tf_session
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/client/pywrap_tf_session.py", line 19, in <module>
    from tensorflow.python.client._pywrap_tf_session import *
AttributeError: _ARRAY_API not found
AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'
AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'

A module that was compiled using NumPy 1.x cannot be run in
NumPy 2.4.4 as it may crash. To support both 1.x and 2.x
versions of NumPy, modules must be compiled with NumPy 2.0.
Some module may need to rebuild instead e.g. with 'pybind11>=2.12'.

If you are a user of the module, the easiest solution will be to
downgrade to 'numpy<2' or try to upgrade the affected module.
We expect that some modules will need time to support NumPy 2.

Traceback (most recent call last):  File "/home/Zacha/capstone/AI-Capstone-2026/Part Gemma/inference.py", line 64, in <module>
    import tensorflow as tf
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/__init__.py", line 47, in <module>
    from tensorflow._api.v2 import __internal__
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/_api/v2/__internal__/__init__.py", line 11, in <module>
    from tensorflow._api.v2.__internal__ import distribute
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/_api/v2/__internal__/distribute/__init__.py", line 8, in <module>
    from tensorflow._api.v2.__internal__.distribute import combinations
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/_api/v2/__internal__/distribute/combinations/__init__.py", line 8, in <module>
    from tensorflow.python.distribute.combinations import env # line: 456
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/distribute/combinations.py", line 33, in <module>
    from tensorflow.python.distribute import collective_all_reduce_strategy
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/distribute/collective_all_reduce_strategy.py", line 25, in <module>
    from tensorflow.python.distribute import cross_device_ops as cross_device_ops_lib
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/distribute/cross_device_ops.py", line 28, in <module>
    from tensorflow.python.distribute import cross_device_utils
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/distribute/cross_device_utils.py", line 22, in <module>
    from tensorflow.python.distribute import values as value_lib
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/distribute/values.py", line 23, in <module>
    from tensorflow.python.distribute import distribute_lib
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/distribute/distribute_lib.py", line 205, in <module>
    from tensorflow.python.data.ops import dataset_ops
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/data/__init__.py", line 21, in <module>
    from tensorflow.python.data import experimental
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/data/experimental/__init__.py", line 98, in <module>
    from tensorflow.python.data.experimental import service
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/data/experimental/service/__init__.py", line 419, in <module>
    from tensorflow.python.data.experimental.ops.data_service_ops import distribute
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/data/experimental/ops/data_service_ops.py", line 26, in <module>
    from tensorflow.python.data.ops import dataset_ops
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/data/ops/dataset_ops.py", line 34, in <module>
    from tensorflow.python.data.ops import iterator_ops
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/data/ops/iterator_ops.py", line 45, in <module>
    from tensorflow.python.training.saver import BaseSaverBuilder
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/training/saver.py", line 50, in <module>
    from tensorflow.python.training import py_checkpoint_reader
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/tensorflow/python/training/py_checkpoint_reader.py", line 19, in <module>
    from tensorflow.python.util._pywrap_checkpoint_reader import CheckpointReader
AttributeError: _ARRAY_API not found
Traceback (most recent call last):
  File "/home/Zacha/capstone/AI-Capstone-2026/Part Gemma/inference.py", line 73, in <module>
    from flax.linen import partitioning as nn_partitioning
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/flax/__init__.py", line 19, in <module>
    from .configurations import (
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/flax/configurations.py", line 93, in <module>
    flax_filter_frames = define_bool_state(
                         ^^^^^^^^^^^^^^^^^^
  File "/home/Zacha/capstone/AI-Capstone-2026/.venv/lib/python3.11/site-packages/flax/configurations.py", line 42, in define_bool_state
    return jax_config.define_bool_state('flax_' + name, default, help)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'Config' object has no attribute 'define_bool_state'
