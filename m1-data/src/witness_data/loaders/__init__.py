"""Schema-adaptive multi-format offline loaders (S3)."""

from .registry import LOADER_REGISTRY, load_file, register_loader, sniff_format
from .schema_match import MatchResult, SchemaMatcher, SchemaMatchError

__all__ = [
    "LOADER_REGISTRY",
    "MatchResult",
    "SchemaMatcher",
    "SchemaMatchError",
    "load_file",
    "register_loader",
    "sniff_format",
]
