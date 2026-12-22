"""Unit tests for JSON Schema Draft 2020-12 compilation and SchemaRegistry compatibility checks."""

from __future__ import annotations

import json
import unittest

from cdecode.core import CDecodeError, SchemaCompatibilityError, SchemaCompilationError
from cdecode.schema import (
    SchemaRegistry,
    check_output_schema_compatibility,
    compile_json_schema,
)


class TestJsonSchemaCompiler(unittest.TestCase):
    def test_many_optional_properties_linear_chain_and_commas(self) -> None:
        # 16 optional properties + 2 required properties -> 2^16 combinations compiled in O(m) linear time!
        props = {f"opt_{i}": {"type": "integer", "minimum": 0, "maximum": 9} for i in range(16)}
        props["req_a"] = {"type": "string", "const": "alpha"}
        props["req_b"] = {"type": "boolean"}
        schema = {
            "type": "object",
            "properties": props,
            "required": ["req_a", "req_b"],
            "additionalProperties": False,
        }
        cs = compile_json_schema(schema)
        self.assertTrue(cs.accepts('{"req_a":"alpha","req_b":true}'))
        self.assertTrue(cs.accepts('{"opt_0":4,"opt_7":9,"opt_15":0,"req_a":"alpha","req_b":false}'))
        self.assertFalse(cs.accepts('{"opt_0":4,"req_a":"alpha"}'))  # missing req_b
        self.assertFalse(cs.accepts('{"req_a":"alpha","req_b":true,}'))  # trailing comma
        self.assertFalse(cs.accepts('{"req_a":"alpha","req_b":true,"extra":1}'))

    def test_wire_escaped_string_patterns_and_formats(self) -> None:
        # Pattern containing raw newline and double-quote must match RFC-8259 escaped JSON wire strings!
        cs_esc = compile_json_schema(
            {
                "type": "object",
                "properties": {"msg": {"type": "string", "pattern": r'^line1\n"quoted"$'}},
                "required": ["msg"],
                "additionalProperties": False,
            }
        )
        wire = json.dumps({"msg": 'line1\n"quoted"'}, separators=(",", ":"))
        self.assertTrue(cs_esc.accepts(wire))

        cs_fmt = compile_json_schema(
            {
                "type": "object",
                "properties": {
                    "d": {"type": "string", "format": "date"},
                    "u": {"type": "string", "format": "uuid"},
                    "em": {"type": "string", "format": "email"},
                    "ip": {"type": "string", "format": "ipv4"},
                },
                "required": ["d", "u", "em", "ip"],
                "additionalProperties": False,
            }
        )
        good = json.dumps(
            {
                "d": "2026-12-22",
                "u": "550e8400-e29b-41d4-a716-446655440000",
                "em": "research@cinc.ci",
                "ip": "192.168.1.42",
            },
            separators=(",", ":"),
        )
        self.assertTrue(cs_fmt.accepts(good))
        bad_ip = good.replace("192.168.1.42", "999.168.1.42")
        self.assertFalse(cs_fmt.accepts(bad_ip))

    def test_modular_multiple_of_tuple_arrays_allof_and_recursive_ref(self) -> None:
        schema = {
            "$defs": {
                "Tree": {
                    "type": "object",
                    "properties": {
                        "val": {
                            "allOf": [
                                {"type": "integer", "minimum": 12, "maximum": 60},
                                {"type": "integer", "multipleOf": 12},
                            ]
                        },
                        "pair": {
                            "type": "array",
                            "prefixItems": [{"type": "string", "enum": ["L", "R"]}, {"type": "integer", "minimum": 0, "maximum": 5}],
                            "items": False,
                            "minItems": 2,
                        },
                        "next": {"anyOf": [{"$ref": "#/$defs/Tree"}, {"type": "null"}]},
                    },
                    "required": ["val", "pair", "next"],
                    "additionalProperties": False,
                }
            },
            "$ref": "#/$defs/Tree",
        }
        cs = compile_json_schema(schema)
        valid_tree = '{"val":24,"pair":["L",3],"next":{"val":60,"pair":["R",0],"next":null}}'
        self.assertTrue(cs.accepts(valid_tree))
        self.assertFalse(cs.accepts('{"val":25,"pair":["L",3],"next":null}'))  # 25 not multipleOf 12
        self.assertFalse(cs.accepts('{"val":24,"pair":["L",3,9],"next":null}'))  # extra tuple item

        with self.assertRaises(SchemaCompilationError):
            compile_json_schema({"type": "integer", "minimum": 50, "maximum": 10})

    def test_schema_registry_pinning_and_compatibility_analyzer(self) -> None:
        reg = SchemaRegistry()
        v1 = {
            "type": "object",
            "properties": {
                "code": {"type": "string", "pattern": "^INV-[0-9]{4}$"},
                "status": {"type": "string", "enum": ["open", "paid", "void"]},
                "amount": {"type": "integer", "minimum": 0, "maximum": 1000},
            },
            "required": ["code", "status", "amount"],
            "additionalProperties": True,
        }
        rec1 = reg.register("invoice", "1.0.0", v1)
        self.assertTrue(rec1.digest.startswith("sha256:"))

        # Re-registering different schema under same version pin must fail
        with self.assertRaises(CDecodeError):
            reg.register("invoice", "1.0.0", {"type": "object"})

        # Narrowed string pattern + narrowed enum + additive optional property -> backward compatible!
        v1_1 = {
            "type": "object",
            "properties": {
                "code": {"type": "string", "pattern": "^INV-20[0-9]{2}$"},
                "status": {"type": "string", "enum": ["open", "paid"]},
                "amount": {"type": "integer", "minimum": 10, "maximum": 500},
                "memo": {"type": "string"},
            },
            "required": ["code", "status", "amount"],
            "additionalProperties": True,
        }
        rec2 = reg.register("invoice", "1.1.0", v1_1, enforce_backward_compat=True)
        self.assertEqual(reg.get("invoice").version, "1.1.0")
        self.assertNotEqual(rec1.digest, rec2.digest)

        # Breaking change: widened regex & raised maximum
        v2_bad = {
            "type": "object",
            "properties": {
                "code": {"type": "string", "pattern": "^[A-Z]{3}-[0-9]{4}$"},
                "status": {"type": "string", "enum": ["open", "paid", "disputed"]},
                "amount": {"type": "integer", "minimum": 0, "maximum": 5000},
            },
            "required": ["code", "status"],
            "additionalProperties": True,
        }
        rep = check_output_schema_compatibility(v1_1, v2_bad)
        self.assertFalse(rep.is_backward_compatible)
        self.assertGreaterEqual(len(rep.breaking_changes), 3)

        with self.assertRaises(SchemaCompatibilityError):
            reg.register("invoice", "2.0.0", v2_bad, enforce_backward_compat=True)


if __name__ == "__main__":
    unittest.main()
