"""Compatibility of guarded MCOS reads across SciPy opaque schemas."""
import unittest

import numpy as np

from src.motion_reconstruction.common._matlab import _opaque_parts


class OpaqueCompatibilityTests(unittest.TestCase):
    def test_supported_schemas_and_text_encodings(self):
        schemas = [('s0', 's1', 's2', 'arr'),
                   ('_TypeSystem', '_Class', '_ObjectMetadata')]
        expected = np.array([3707764736, 2, 1, 1, 1, 5], dtype=np.uint32)
        for fields in schemas:
            for binary in (True, False):
                with self.subTest(fields=fields, binary=binary):
                    value = np.empty(1, dtype=[(name, object) for name in fields])
                    system, name, metadata = fields[-3:]
                    value[system][0] = b'MCOS' if binary else 'MCOS'
                    value[name][0] = b'timeseries' if binary else 'timeseries'
                    value[metadata][0] = expected
                    class_name, handle = _opaque_parts(value)
                    self.assertEqual(class_name, 'timeseries')
                    np.testing.assert_array_equal(handle, expected)

    def test_unknown_schema_and_type_system_rejected(self):
        with self.assertRaisesRegex(ValueError, 'fields'):
            _opaque_parts(np.zeros(1, dtype=[('unknown', object)]))
        value = np.empty(1, dtype=[('s1', object), ('s2', object), ('arr', object)])
        value[0] = ('other', 'timeseries', np.arange(6))
        with self.assertRaisesRegex(ValueError, 'type system'):
            _opaque_parts(value)


if __name__ == '__main__':
    unittest.main()
