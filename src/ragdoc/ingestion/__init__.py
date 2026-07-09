"""Document ingestion: loading files and splitting them into chunks."""

from ragdoc.ingestion.chunker import RecursiveChunker
from ragdoc.ingestion.loaders import SUPPORTED_EXTENSIONS, load_file, load_path

__all__ = ["RecursiveChunker", "SUPPORTED_EXTENSIONS", "load_file", "load_path"]
