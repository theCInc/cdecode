"""JSON Schema Draft 2020-12 compiler and immutable versioned SchemaRegistry."""

from cdecode.schema.compiler import (
    FORMAT_PATTERNS,
    CompiledSchema,
    JsonSchemaCompiler,
    compile_json_schema,
    compile_multiple_of_integer_dfa,
    escape_raw_dfa_to_json_wire_string_dfa,
)
from cdecode.schema.registry import (
    CompatibilityReport,
    SchemaRecord,
    SchemaRegistry,
    check_output_schema_compatibility,
)

__all__ = [
    "FORMAT_PATTERNS",
    "CompatibilityReport",
    "CompiledSchema",
    "JsonSchemaCompiler",
    "SchemaRecord",
    "SchemaRegistry",
    "check_output_schema_compatibility",
    "compile_json_schema",
    "compile_multiple_of_integer_dfa",
    "escape_raw_dfa_to_json_wire_string_dfa",
]
